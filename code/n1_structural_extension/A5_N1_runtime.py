"""N1 native five-condition execution. Import is CPU-only; GPU only in workers.

Uses the frozen E3 native generator and retained-base LoRA probes. No diagnostic
candidate scoring, no N1 sample selection, and no automatic launch of inference.
"""
from __future__ import annotations
from contextlib import ExitStack, nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

MODELS=('seed44','seed46')
CONDITIONS=('clean','target_off','control_L12_off','control_L15_off','control_L16_off')
LAYERS=(18,12,15,16)
SUFFIX='<|im_start|>assistant\n<think>\n\n</think>\n\n'

def need(ok,text):
    if not ok: raise ValueError(text)
def stable(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read(path):
    def unique(items):
        d={}
        for k,v in items:
            need(k not in d,'Duplicate JSON key '+k); d[k]=v
        return d
    def bad(v): raise ValueError('Nonfinite JSON '+v)
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique,parse_constant=bad)
def atomic(ctx,path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    ctx['helpers']['old'].atomic_json(Path(path),value)

def helpers(ctx):
    d=ctx['helpers']
    return SimpleNamespace(d=SimpleNamespace(old=d['old'],runtime=d['runtime'],scorer=d['strict']),
                           scan=d['scan'],projection=d['proj'])

def conditions(ctx):
    cs=ctx['plan']['conditions']
    need([c['name'] for c in cs]==list(CONDITIONS),'Five-condition plan changed')
    need(cs[0]['targets']==[] and cs[0]['scale_factor']==1.0,'Clean intervention changed')
    for c,layer in zip(cs[1:],LAYERS):
        need(c['targets']==[{'layer':layer,'projection':'o_proj'}] and c['scale_factor']==0.0,'Frozen target/control changed')
    return {c['name']:c for c in cs}

def tokenized(tokenizer,rows,expected,refs,reference_texts=None):
    """Only system/user enters template; gold is used solely for output budget."""
    need(len(rows)==len(expected) and {r['trace_id'] for r in rows}==set(expected),'Token/source coverage mismatch')
    prepared={}
    for r in rows:
        tid=r['trace_id']; need(tid not in prepared,'Repeated input trace')
        messages=r['messages']
        need([m['role'] for m in messages]==['system','user'],'Reference/extra role in inference input')
        need(all(isinstance(m['content'],str) for m in messages),'Nontext input')
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        need(prompt.endswith(SUFFIX),'Nonthinking boundary changed')
        ids=tokenizer(prompt)['input_ids']
        need(isinstance(ids,list) and ids and all(type(x) is int and x>=0 for x in ids),'Invalid input IDs')
        need(ids==tokenizer(prompt,add_special_tokens=False)['input_ids'],'Special-token behavior changed')
        need(ids==tokenizer(prompt,truncation=True,max_length=1024)['input_ids'] and len(ids)<=1024,'Input truncation forbidden')
        direct=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        need(isinstance(direct,list) and direct==ids,'Direct/two-stage tokenization mismatch')
        ph=hashlib.sha256(prompt.encode('utf-8')).hexdigest(); ih=digest(ids); e=expected[tid]
        need(ph==e['prompt_sha256'] and ih==e['input_ids_sha256'],'Frozen prompt/token hash changed: '+tid)
        if 'input_ids' in e: need(ids==e['input_ids'],'Historical engineering IDs differ')
        gold=refs[tid].get('gold',refs[tid].get('label'))
        need(isinstance(gold,dict),'Reference missing')
        if reference_texts is not None:
            original=json.loads(reference_texts[tid])
            need(stable(original)==stable(gold),'Reference text/semantic reference mismatch')
        else: original=gold
        answer=json.dumps(original,ensure_ascii=False,separators=(',',':'))
        ai=tokenizer(answer,add_special_tokens=False)['input_ids']
        both=tokenizer(prompt+answer,add_special_tokens=False)['input_ids']
        need(both[:len(ids)]==ids,'Answer boundary changes prompt')
        need(len(ai)+1<=256 and len(both)-len(ids)+1<=256,'Reference exceeds frozen output budget')
        if 'prompt_tokens' in e: need(len(ids)==e['prompt_tokens'],'Prompt count differs')
        if 'reference_tokens_plus_eos' in e: need(len(ai)+1==e['reference_tokens_plus_eos'],'Reference token count differs')
        if 'continuation_tokens_plus_eos' in e: need(len(both)-len(ids)+1==e['continuation_tokens_plus_eos'],'Reference continuation differs')
        prepared[tid]={'trace_id':tid,'prompt':prompt,'prompt_sha256':ph,'input_ids':ids,'input_ids_sha256':ih,'prompt_tokens':len(ids)}
    return prepared

def native(ctx,model,tokenizer,item,device,torch):
    old=ctx['helpers']['preflight'].generate_native(model,tokenizer,item,device,torch)
    return {'new_tokens':old['generated_ids'],'raw_prediction':old['raw_prediction'],
            'token_count':old['generated_token_count'],'hit_max_new_tokens':old['hit_max_new_tokens'],'seconds':old['seconds']}

def validate_generation(g,tokenizer=None):
    ids=g['new_tokens']
    need(isinstance(ids,list) and 1<=len(ids)<=256 and all(type(x) is int and x>=0 for x in ids),'Malformed saved generation tokens')
    need(type(g['token_count']) is int and g['token_count']==len(ids),'Saved generation count mismatch')
    need(type(g['hit_max_new_tokens']) is bool and g['hit_max_new_tokens']==(len(ids)>=256),'Saved generation limit mismatch')
    need(isinstance(g['raw_prediction'],str),'Raw output missing')
    need(type(g['seconds']) in (int,float) and math.isfinite(g['seconds']) and g['seconds']>=0,'Bad generation timing')
    if tokenizer is not None:
        need(tokenizer.decode(ids,skip_special_tokens=True).strip()==g['raw_prediction'],'Saved raw text differs from saved tokens')

def equal(a,b):
    return set(a)==set(b) and all(a[t]['new_tokens']==b[t]['new_tokens'] and a[t]['raw_prediction']==b[t]['raw_prediction'] for t in a)

def sample(ctx,model_id,condition,row,item,g):
    value={'config_hash':ctx['config_hash'],'model':model_id,'condition':condition,'trace_id':row['trace_id'],
           'protocol_id':row['protocol_id'],'pair_id':row['pair_id'],'actual_length':row['actual_length'],
           'prompt_sha256':item['prompt_sha256'],'input_ids_sha256':item['input_ids_sha256'],
           'input_row_sha256':digest(row),'reference_sha256':digest(ctx['refs'][row['trace_id']]),
           'raw_prediction':g['raw_prediction'],'generation':g}
    return value

def validate_saved(ctx,v,model_id,condition,row,item,tokenizer=None):
    expected=sample(ctx,model_id,condition,row,item,v['generation'])
    need(v==expected,'Saved sample binding or fields differ')
    validate_generation(v['generation'],tokenizer)
    need(v['raw_prediction']==v['generation']['raw_prediction'],'Raw output aliases disagree')
    return v

def adapter_unchanged(ctx,model_id):
    a=ctx['plan']['model_identity']['adapters'][model_id]
    for filename,key in [('adapter_model.safetensors','weight_sha256'),('adapter_config.json','config_sha256')]:
        need(sha(Path(a['path'])/filename)==a[key],'Adapter file changed: '+filename)

def runtime_identity(ctx):
    runtime=deepcopy(ctx['plan']['model_identity'])
    guards=ctx['base_stats_after_hash']
    need(set(guards)==set(runtime['base_weights']),'Fresh base hash guards incomplete')
    for name,item in guards.items():
        p=Path(runtime['model_path'])/name; s=p.stat()
        need(s.st_size==item['bytes'] and s.st_mtime_ns==item['mtime_ns'],'Base changed after content hash')
        need(item['bytes']==runtime['base_weights'][name]['bytes'],'Base size mismatch')
        runtime['base_weights'][name].update({'bytes':item['bytes'],'mtime_ns':item['mtime_ns']})
    return runtime

def load(ctx,model_id,folder):
    need(model_id in MODELS,'Unknown checkpoint')
    return ctx['helpers']['confirm'].load_model(runtime_identity(ctx),model_id,folder,helpers(ctx))

def hooks(entries):
    return {e['name']:[len(e['module']._forward_hooks),len(e['module']._forward_pre_hooks)] for e in entries}

def check_observed(entries,cond,observed,minimum,require_cached=True):
    targets={(t['layer'],t['projection']) for t in cond['targets']}
    wanted={e['name'] for e in entries if (e['layer'],e['projection']) in targets}
    need(set(observed)==wanted,'Observed projection names differ')
    for name,v in observed.items():
        need(v['full_sequence_calls']>=minimum,'Missing prefill calls at '+name)
        if require_cached: need(v['cached_single_token_calls']>0,'Missing cached calls at '+name)

def phase_run(ctx,model_id,name,cond,selected,model,tokenizer,entries,device,torch,folder,probe=False):
    h=helpers(ctx); cf=ctx['helpers']['confirm']; targets={(t['layer'],t['projection']) for t in cond['targets']}
    chosen=[e for e in entries if (e['layer'],e['projection']) in targets]
    before=hooks(entries); results={}; probes={}
    with cf.intervention(entries,cond,h),cf.observed_scaling(entries,cond) as observed:
        for i,item in enumerate(selected,1):
            with ExitStack() as stack:
                live={e['name']:stack.enter_context(ctx['helpers']['preflight'].effective_update_probe(e,torch)) for e in chosen} if probe and i==1 else {}
                g=native(ctx,model,tokenizer,item,device,torch)
            validate_generation(g,tokenizer); need(not g['hit_max_new_tokens'],'Engineering generation hit token limit')
            if live: probes={name:dict(v) for name,v in live.items()}
            results[item['trace_id']]=g
            atomic(ctx,folder/name/(item['trace_id']+'.json'),{'config_hash':ctx['config_hash'],'model':model_id,
                   'phase':name,'trace_id':item['trace_id'],'input_ids_sha256':item['input_ids_sha256'],'generation':g})
            print(f'[{model_id}/{name}] {i}/{len(selected)} tokens={g["token_count"]} seconds={g["seconds"]:.1f}',flush=True)
    h.scan.assert_scales(entries); need(hooks(entries)==before,'Engineering observer hooks leaked')
    if targets: check_observed(entries,cond,observed,len(selected))
    if probe:
        need(set(probes)=={e['name'] for e in chosen},'Effective probe missing')
        for entry in chosen:
            p=probes[entry['name']]; need(p.get('base_retained') is True,'Base projection not observed')
            need(p.get('observed_scale')==entry['original_scale']*cond['scale_factor'],'Effective scale mismatch')
            if cond['scale_factor']==0: need(p.get('output_equals_base') is True,'Off projection differs from retained base')
            else: need(p.get('max_abs_adapter_effect',0)>0,'No observable enabled LoRA contribution')
    return results,{'count':len(results),'observer':observed,'effective_probes':probes,'hooks_removed':True,'scalings_restored':True}

def completed_engineering(ctx,model_id):
    folder=Path(ctx['out'])/'engineering'/model_id; marker=read(folder/'complete.json')
    need(marker['config_hash']==ctx['config_hash'] and marker['model']==model_id and marker['status']=='N1_ENGINEERING_PASS','Preflight marker mismatch')
    paths={str(p.relative_to(folder)).replace('\\','/'):p for p in folder.rglob('*.json') if p.name not in ('complete.json','error.json')}
    need(set(paths)==set(marker['files_sha256']),'Preflight coverage/files changed')
    for name,p in paths.items(): need(sha(p)==marker['files_sha256'][name],'Preflight artifact changed: '+name)
    r=read(folder/'report.json')
    need(r['status']=='N1_ENGINEERING_PASS' and r['config_hash']==ctx['config_hash'] and r['model']==model_id,'Preflight report mismatch')
    need(r['engineering_outputs']==180 and r['formal_N1_outputs']==0,'Preflight counts changed')
    return folder,r

def engineering(ctx,model_id):
    """Exactly 180 separate engineering outputs per checkpoint; zero N1 outputs."""
    cs=conditions(ctx); out=Path(ctx['out']); folder=out/'engineering'/model_id
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists(): return completed_engineering(ctx,model_id)[1]
    # Do not silently reuse partially successful preflights. Controller may use a
    # fresh execution directory after investigating an interrupted attempt.
    need(not any(folder.iterdir()),'Partial engineering directory exists; preserve it and use a fresh bound run directory')
    old=ctx['helpers']['old']; report={'status':'INCOMPLETE','config_hash':ctx['config_hash'],'model':model_id,'phases':{},'formal_N1_outputs':0}
    with old.process_lock(Path(tempfile.gettempdir())/'a5_n1_cuda0.lock'),old.process_lock(out/'worker.lock'):
        try:
            model,tokenizer,entries,device,torch=load(ctx,model_id,folder)
            prepared=tokenized(tokenizer,ctx['inputs'],ctx['tokens'],ctx['refs'],ctx['reference_texts'])
            smoke=tokenized(tokenizer,ctx['smoke_inputs'],ctx['smoke_tokens'],ctx['smoke_refs'],ctx.get('smoke_reference_texts'))
            need(len(smoke)==12 and not (set(smoke)&set(prepared)),'Engineering/formal trace overlap or wrong smoke count')
            selected=[smoke[r['trace_id']] for r in ctx['smoke_inputs']]
            atomic(ctx,folder/'tokenization.json',{'config_hash':ctx['config_hash'],'formal_count':len(prepared),'smoke_count':len(smoke),
                   'formal':[{'trace_id':t,'prompt_sha256':v['prompt_sha256'],'input_ids_sha256':v['input_ids_sha256']} for t,v in prepared.items()],
                   'smoke':list(smoke.values()),'reference_in_input':False})
            class ExpectedInterrupt(Exception): pass
            h=helpers(ctx)
            for cond in list(cs.values())[1:]:
                try:
                    with ctx['helpers']['confirm'].intervention(entries,cond,h): raise ExpectedInterrupt()
                except ExpectedInterrupt: pass
                h.scan.assert_scales(entries)
            report['exception_restoration_pass']=True
            noop={'name':'noop','targets':[{'layer':i,'projection':'o_proj'} for i in LAYERS],'scale_factor':1.0}
            phases=[('clean',cs['clean'],False),('repeat',cs['clean'],False),('noop',noop,True)]
            for c in list(cs.values())[1:]:
                phases.extend([(c['name'],c,True),(c['name']+'_repeat',c,False),('restored_after_'+c['name'],cs['clean'],False)])
            values={}
            for name,cond,probe in phases:
                current,detail=phase_run(ctx,model_id,name,cond,selected,model,tokenizer,entries,device,torch,folder,probe)
                if name in ('repeat','noop') or name.startswith('restored_after_'):
                    need(equal(values['clean'],current),'Clean token reproduction failed: '+name); detail['token_reproduction']='clean'
                elif name.endswith('_repeat'):
                    need(equal(values[name[:-7]],current),'Off repeat failed: '+name); detail['token_reproduction']=name[:-7]
                values[name]=current; report['phases'][name]=detail; atomic(ctx,folder/'report.json',report)
            historical=ctx.get('historical_smoke',{}).get(model_id)
            if historical is not None:
                need(set(historical)==set(smoke),'Historical smoke coverage differs')
                matched=sum(values['clean'][tid]['raw_prediction']==historical[tid] for tid in smoke)
                report['historical_clean_match']={'matched':matched,'count':12}
                need(matched==12,'Original historical clean drift requires review')
            else: report['historical_clean_match']='NOT_CHECKED; repeat/restoration only'
            adapter_unchanged(ctx,model_id); runtime_identity(ctx)
            report.update(status='N1_ENGINEERING_PASS',engineering_outputs=180,tokenization_formal_checked=768,
                          adapter_files_unchanged=True,all_scalings_restored=True,peak_allocated_gib=torch.cuda.max_memory_allocated(0)/1024**3)
            atomic(ctx,folder/'report.json',report)
            filehash={str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in folder.rglob('*.json') if p.name not in ('complete.json','error.json')}
            atomic(ctx,folder/'complete.json',{'status':report['status'],'config_hash':ctx['config_hash'],'model':model_id,'files_sha256':filehash})
            print(f'[{model_id}] N1_ENGINEERING_PASS: 180 engineering outputs; N1 formal=0',flush=True)
            return report
        except Exception as exc:
            report.update(status='FAILED_DO_NOT_INFER',error=type(exc).__name__+': '+str(exc))
            atomic(ctx,folder/'error.json',report); raise

def runtime_replay(ctx,model_id,smoke,model,tokenizer,entries,device,torch,folder):
    source,_=completed_engineering(ctx,model_id)
    rows=ctx['smoke_inputs']; first_pair=rows[0]['pair_id'] if 'pair_id' in rows[0] else None
    if first_pair is not None: chosen=[r for r in rows if r['pair_id']==first_pair]
    else:
        # E3 rows do not necessarily expose pair_id: select first fixed pair by
        # the reference metadata rather than by observed output correctness.
        ref=ctx['smoke_refs']; pair=ref[rows[0]['trace_id']]['pair_id']
        chosen=[r for r in rows if ref[r['trace_id']]['pair_id']==pair]
    need(len(chosen)==2,'Runtime replay requires the fixed first complete engineering pair')
    selected=[smoke[r['trace_id']] for r in chosen]; cs=conditions(ctx)
    phases=[('clean',cs['clean'])]+[(n,cs[n]) for n in CONDITIONS[1:]]+[('restored',cs['clean'])]
    report={'config_hash':ctx['config_hash'],'model':model_id,'count':12,'phases':{}}
    for name,cond in phases:
        values,detail=phase_run(ctx,model_id,name,cond,selected,model,tokenizer,entries,device,torch,folder,probe=False)
        expected_phase='clean' if name=='restored' else name
        expected={t:read(source/expected_phase/(t+'.json'))['generation'] for t in values}
        need(equal(expected,values),'Fresh model does not reproduce bound engineering outputs: '+name)
        report['phases'][name]=detail
    report['status']='PASS'; atomic(ctx,folder/'report.json',report); return report

def result_file(folder,trace_id):
    need(isinstance(trace_id,str) and trace_id and all(c.isalnum() or c in '_-.' for c in trace_id) and trace_id not in ('.','..'),'Unsafe trace filename')
    return folder/(trace_id+'.json')

def generate_model(ctx,model_id):
    cs=conditions(ctx); out=Path(ctx['out']); completed_engineering(ctx,model_id)
    # Also require the other checkpoint to have completed engineering before N1.
    for m in MODELS: completed_engineering(ctx,m)
    folder=out/'runtime_workers'/model_id; folder.mkdir(parents=True,exist_ok=True)
    old=ctx['helpers']['old']
    with old.process_lock(Path(tempfile.gettempdir())/'a5_n1_cuda0.lock'),old.process_lock(out/'worker.lock'):
        attempt=Path(tempfile.mkdtemp(prefix='attempt_',dir=str(folder)))
        try:
            model,tokenizer,entries,device,torch=load(ctx,model_id,attempt)
            prepared=tokenized(tokenizer,ctx['inputs'],ctx['tokens'],ctx['refs'],ctx['reference_texts'])
            smoke=tokenized(tokenizer,ctx['smoke_inputs'],ctx['smoke_tokens'],ctx['smoke_refs'],ctx.get('smoke_reference_texts'))
            replay=runtime_replay(ctx,model_id,smoke,model,tokenizer,entries,device,torch,attempt/'engineering_replay')
            for name,cond in cs.items():
                job=out/'results'/model_id/name; job.mkdir(parents=True,exist_ok=True)
                expected={r['trace_id']+'.json' for r in ctx['inputs']}
                found={p.name for p in job.glob('*.json') if p.name!='complete.json'}
                need(found<=expected,'Unexpected formal result files')
                existing={}
                for row in ctx['inputs']:
                    p=result_file(job,row['trace_id'])
                    if p.exists(): existing[row['trace_id']]=validate_saved(ctx,read(p),model_id,name,row,prepared[row['trace_id']],tokenizer)
                marker=job/'complete.json'
                if marker.exists():
                    done=read(marker)
                    need(done['config_hash']==ctx['config_hash'] and done['model']==model_id and done['condition']==name and done['count']==768,'Completed job identity mismatch')
                    need(set(done['files_sha256'])==expected and len(existing)==768,'Incomplete completed job')
                    for fn,h in done['files_sha256'].items(): need(sha(job/fn)==h,'Completed sample changed')
                    print(f'[{model_id}/{name}] VERIFIED_COMPLETE 768/768',flush=True); continue
                before=hooks(entries); new=0; needs_cached=False
                with ctx['helpers']['confirm'].intervention(entries,cond,helpers(ctx)),ctx['helpers']['confirm'].observed_scaling(entries,cond) as observed:
                    for i,row in enumerate(ctx['inputs'],1):
                        tid=row['trace_id']
                        if tid not in existing:
                            item=prepared[tid]; g=native(ctx,model,tokenizer,item,device,torch)
                            v=sample(ctx,model_id,name,row,item,g); validate_saved(ctx,v,model_id,name,row,item,tokenizer)
                            atomic(ctx,result_file(job,tid),v); existing[tid]=v; new+=1
                            needs_cached=needs_cached or g['token_count']>1
                            if i%16==0 or i==768: print(f'[{model_id}/{name}] {i}/768 new_this_attempt={new}',flush=True)
                ctx['helpers']['scan'].assert_scales(entries); need(hooks(entries)==before,'Formal observer hooks leaked')
                if cond['targets'] and new: check_observed(entries,cond,observed,new,needs_cached)
                need(len(existing)==768,'Formal output coverage incomplete')
                adapter_unchanged(ctx,model_id); runtime_identity(ctx)
                hashes={p.name:sha(p) for p in job.glob('*.json') if p.name!='complete.json'}
                need(set(hashes)==expected,'Final file coverage differs')
                atomic(ctx,marker,{'status':'COMPLETE','config_hash':ctx['config_hash'],'model':model_id,'condition':name,'count':768,
                                 'files_sha256':hashes,'all_scalings_restored':True,'adapter_files_unchanged':True,'observer':observed,
                                 'engineering_replay_sha256':sha(attempt/'engineering_replay/report.json')})
                print(f'[{model_id}/{name}] COMPLETE',flush=True)
            atomic(ctx,attempt/'complete.json',{'status':'COMPLETE','config_hash':ctx['config_hash'],'model':model_id,'conditions':list(CONDITIONS),
                   'engineering_outputs':12,'formal_outputs':3840,'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/1024**3})
        except Exception as exc:
            atomic(ctx,attempt/'error.json',{'status':'FAILED','config_hash':ctx['config_hash'],'model':model_id,'error':type(exc).__name__+': '+str(exc)}); raise

def self_tests():
    names=[]
    def check(n,x): need(x,'Runtime self-test '+n); names.append(n)
    def reject(n,fn):
        try: fn()
        except (ValueError,KeyError,TypeError): check(n,True)
        else: check(n,False)
    g={'new_tokens':[1,2],'raw_prediction':'ok','token_count':2,'hit_max_new_tokens':False,'seconds':0.1}
    validate_generation(g); check('native_shape',True)
    for name,value in [('new_tokens',[]),('new_tokens',[True]),('token_count',1),('hit_max_new_tokens',True),('seconds',float('nan'))]:
        bad=deepcopy(g); bad[name]=value; reject('bad_'+name,lambda bad=bad:validate_generation(bad))
    check('repeat_ignores_latency',equal({'x':g},{'x':dict(g,seconds=99)}))
    check('repeat_keeps_token_identity',not equal({'x':g},{'x':dict(g,new_tokens=[2,1])}))
    reject('unsafe_filename',lambda:result_file(Path('.'),'../escape'))
    cs=[{'name':n,'targets':[] if i==0 else [{'layer':LAYERS[i-1],'projection':'o_proj'}],'scale_factor':1.0 if i==0 else 0.0} for i,n in enumerate(CONDITIONS)]
    check('condition_order',list(conditions({'plan':{'conditions':cs}}))==list(CONDITIONS))
    bad=deepcopy(cs); bad[-1]['targets'][0]['layer']=17
    reject('no_control_reselection',lambda:conditions({'plan':{'conditions':bad}}))
    # A tiny tokenizer checks role exclusion, exact identity and reference budget.
    class Tok:
        def apply_chat_template(self,messages,tokenize=False,return_dict=False,**kwargs):
            t='|'.join(m['content'] for m in messages)+SUFFIX
            return [ord(c) for c in t] if tokenize else t
        def __call__(self,text,**kwargs):
            a=[ord(c) for c in text]
            return {'input_ids':a[:kwargs['max_length']] if kwargs.get('truncation') else a}
        def decode(self,ids,**kwargs): return ''.join(chr(c) for c in ids)
    tok=Tok(); rr={'trace_id':'t','messages':[{'role':'system','content':'S'},{'role':'user','content':'U'}]}
    prompt=tok.apply_chat_template(rr['messages']); expected={'t':{'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'input_ids_sha256':digest(tok(prompt)['input_ids'])}}
    refs={'t':{'gold':{'is_valid':True,'state_changes':[],'first_invalid_step':None}}}
    tt=tokenized(tok,[rr],expected,refs); check('only_two_message_tokenization',len(tt)==1)
    bad=deepcopy(rr);bad['messages'].append({'role':'assistant','content':'leak'})
    reject('assistant_leak',lambda:tokenized(tok,[bad],expected,refs))
    bad=deepcopy(expected);bad['t']['input_ids_sha256']='0'*64
    reject('token_drift',lambda:tokenized(tok,[rr],bad,refs))
    long=deepcopy(rr);long['messages'][1]['content']='U'*1100
    reject('truncation',lambda:tokenized(tok,[long],expected,refs))
    original='{"is_valid":true,"state_changes":[],"first_invalid_step":null}'
    sorted_refs={'t':{'gold':json.loads(stable(refs['t']['gold']))}}
    check('original_reference_order_accepted',len(tokenized(tok,[rr],expected,sorted_refs,{'t':original}))==1)
    reject('reference_text_semantic_drift',lambda:tokenized(tok,[rr],expected,refs,{'t':'{}'}))
    entries=[{'layer':18,'projection':'o_proj','name':'L18'}]
    cond={'targets':[{'layer':18,'projection':'o_proj'}]}
    check_observed(entries,cond,{'L18':{'full_sequence_calls':1,'cached_single_token_calls':0}},1,False)
    check('single_EOS_formal_output_retained',True)
    reject('missing_actual_cache_calls',lambda:check_observed(entries,cond,{'L18':{'full_sequence_calls':1,'cached_single_token_calls':0}},1,True))
    # Resume checks bind exact raw output, frozen input and reference, not scores.
    row={'trace_id':'t','protocol_id':'p','pair_id':'pair','actual_length':4,'messages':rr['messages']}
    c={'config_hash':'bound','refs':{'t':refs['t']}}
    val=sample(c,'seed44','clean',row,tt['t'],g)
    validate_saved(c,val,'seed44','clean',row,tt['t']);check('resume_bound_sample',True)
    for field,value in [('config_hash','wrong'),('reference_sha256','wrong'),('raw_prediction','wrong')]:
        bad=deepcopy(val);bad[field]=value
        reject('resume_reject_'+field,lambda bad=bad:validate_saved(c,bad,'seed44','clean',row,tt['t']))
    return {'passed':len(names),'total':len(names),'cases':names,'scope':'CPU constructed only; GPU not tested locally'}
