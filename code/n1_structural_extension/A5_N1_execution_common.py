"""Shared immutable identities and CPU checks for frozen N1 execution."""
from __future__ import annotations
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

PLAN_HASH='afd79325c9d79fe3420ff782508d8216fd19652d3ff24321e0a07dfacef0fd73'
FREEZE_SHA='10ebf10818f40b1408c7a4aaf3cf6c6bd82e80a687b56dadd1475094db769cc1'
E3_HASH='9639a355bce819bf05e701fca3744ca6fbb83beca778bf5ec04c229735faed08'
E3_TOKEN_SHA='c3c9fa268b538aaf0280538f61a5124be5c3d51afb32c84c413f29402ecfe7fa'
MODELS=['seed44','seed46']
CONDITIONS=['clean','target_off','control_L12_off','control_L15_off','control_L16_off']
NEW_FILES=['A5_N1_execution_common.py','A5_N1_runtime.py','A5_N1_analyze.py','A5_N1_run.py']
LEGACY={
 'strict':('A5_E0_2b_score_audit.py','d162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060'),
 'old':('A5_E1_run_pilot_v2.py','bc880a17bcef153bae777292244e8702a91eb292e0b9ceb0b3cb13749e596473'),
 'runtime':('A5_E0_3_runtime_check_v2.py','029d6fddc706f13a40ea89b46c60c7b5ec4e32392e7d819bb6c9e81ea2e99f12'),
 'scan':('A5_E2_scan_layer_groups.py','d416ad17b9713128cd296b30f312c2a3957e73875b172b11af0c4e4603d794c5'),
 'proj':('A5_E2_scan_projections.py','6f8bd5fe09de7106b5142d3a2605523aee736a22d378c0a1c067040bdfc2cd60'),
 'confirm':('A5_E2_run_confirmation.py','6d2784cd30b7c55ed2f305c1b7191202a79ae6d12790848daf3dbb82ef9d17f9'),
 'preflight':('A5_E3_runtime_preflight.py','5e31010a6954bd772ed779a8cde0c5df1370bce886ccddcb5cdca1d39df2e840'),
}

def need(ok,message):
    if not ok: raise ValueError(message)
def stable(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read(p):
    def unique(items):
        out={}
        for k,v in items: need(k not in out,'Duplicate JSON key '+k); out[k]=v
        return out
    def fail(x): raise ValueError('Nonfinite JSON: '+x)
    return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=unique,parse_constant=fail)
def rows(p):
    # Dataset files are already hash-bound; each nonblank line is one object.
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def info(p):
    p=Path(p).resolve(); need(p.is_file(),'Missing file: '+str(p))
    return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
def verify(item):
    p=Path(item['path']); need(p.is_file() and sha(p)==item['sha256'],'Bound file changed/missing: '+str(p)); return p
def atomic_json(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp'); q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); q.replace(p)
def import_file(name,p):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m
def helpers(helper_dir=None):
    sys.dont_write_bytecode=True; here=Path(__file__).resolve().parent; hd=Path(helper_dir or here).resolve(); modules={}
    for key,(name,h) in LEGACY.items():
        p=hd/name; need(p.is_file() and sha(p)==h,'Frozen helper changed/missing: '+str(p))
        modules[key]=import_file('n1_bound_'+key,p)
    p=here/'A5_N1_freeze_design.py'; need(sha(p)==FREEZE_SHA,'N1.4 freeze implementation changed')
    f=import_file('n1_bound_freeze',p); f.load_helpers(); modules['freeze']=f
    return modules

def check_manifest(folder):
    folder=Path(folder); seen=set()
    for line in (folder/'sha256sums.txt').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        need(name and name not in seen and '/' not in name and '\\' not in name and name not in ('.','..'),'Unsafe/repeated manifest entry')
        seen.add(name); need(sha(folder/name)==h,'Frozen manifest mismatch: '+name)
    return seen

def load_plan(folder,h,verify_sources=True):
    folder=Path(folder).resolve(); manifest=check_manifest(folder)
    need('plan.json' in manifest and 'report.json' in manifest,'Missing freeze receipt')
    envelope=read(folder/'plan.json'); p=envelope['plan']
    need(envelope['plan_hash']==PLAN_HASH and digest(p)==PLAN_HASH,'Unexpected N1 plan hash')
    need(p['status']=='DATA_AND_ANALYSIS_PLAN_FROZEN_RUNNER_PENDING' and p['ready_for_inference'] is False,'Unsupported plan state')
    r=read(folder/'report.json'); need(r['plan_hash']==PLAN_HASH and r['status']==p['status'],'Freeze report mismatch')
    need(p['models']==MODELS and [c['name'] for c in p['conditions']]==CONDITIONS,'Unsupported model/condition order')
    need(p['counts']['native_outputs']==7680 and p['counts']['protocols']==96,'Wrong frozen size')
    for name,v in p['data_files'].items():
        need(name in manifest and Path(name).name==name,'Unbound frozen data filename')
        need(sha(folder/name)==v['sha256'],'Frozen data bytes changed: '+name)
    if verify_sources:
        for item in p['source_binding']['all_bound_files']: verify(item)
        verify(p['source_binding']['n1_3_report']); verify(p['source_binding']['n1_3_manifest'])
    f=h['freeze']; candidate=rows(folder/'audited_candidates.jsonl'); protocols=rows(folder/'protocols.jsonl')
    expected_i,expected_r,expected_g,expected_m=f.validate_data(protocols,candidate)
    inputs=rows(folder/'inputs.jsonl'); refs=rows(folder/'references.jsonl'); groups=read(folder/'protocol_groups.json')
    need(stable(inputs)==stable(expected_i) and stable(refs)==stable(expected_r),'Final inputs/references changed')
    need(stable(groups)==stable(expected_g) and stable(read(folder/'source_row_map.json'))==stable(expected_m),'Group/source mapping changed')
    tokens=read(folder/'tokenization_checks.json'); source_report=read(verify(p['source_binding']['n1_3_report']))
    f.check_pass_report(source_report); f.validate_token_rows(tokens,inputs,source_report['tokenizer'])
    for x in inputs: need(re.fullmatch(r'[A-Za-z0-9_-]+',x['trace_id']) is not None,'Unsafe trace filename')
    ep=verify(p['source_binding']['e3_model_scorer_identity']); ew=read(ep)
    need(ew['plan_hash']==E3_HASH and digest(ew['plan'])==E3_HASH,'E3 identity changed')
    e3=ew['plan']; originals={}
    for name in ('inputs.jsonl','references.jsonl','smoke_ids.json'):
        item=e3['prepared_files'][name]; originals[name]=verify(item)
    full_inputs={x['trace_id']:x for x in rows(originals['inputs.jsonl'])}
    full_refs={x['trace_id']:x for x in rows(originals['references.jsonl'])}
    selection=read(originals['smoke_ids.json']); tids=[s['trace_id'] for s in selection]
    need(len(tids)==len(set(tids))==12 and len({s['pair_id'] for s in selection})==6,'Incorrect engineering cohort')
    smoke=[full_inputs[t] for t in tids]; sr={}
    for x in smoke:
        ref=copy.deepcopy(full_refs[x['trace_id']]); parsed=f.S.parse_rendered(x['messages'][1]['content'])
        need(len(parsed)==1 and [m['role'] for m in x['messages']]==['system','user'],'Engineering messages invalid')
        prot,events,initial=parsed[0]; need(prot['protocol_id']==x['protocol_id'] and ref['events']==events,'Engineering identity changed')
        need(stable(f.H.independent_reference(prot,events))==stable(ref['label']),'Engineering label replay failed')
        ref.update(initial_state=initial,gold=ref['label']); sr[x['trace_id']]=ref
    need(not ({x['protocol_id'] for x in smoke}&{x['protocol_id'] for x in inputs}),'Engineering/formal overlap')
    # Compare graph invariants too: IDs alone are not adequate exclusion.
    certs={f.S.root_agnostic_certificate(x) for x in protocols}
    need(all(f.S.root_agnostic_certificate(f.S.parse_rendered(x['messages'][1]['content'])[0][0]) not in certs for x in smoke),'Engineering/formal graph overlap')
    bound_old=source_report['sources']; matches=[x for x in bound_old if x['sha256']==E3_TOKEN_SHA]
    need(len(matches)==1,'Cannot locate frozen historical token records'); old_token=read(verify(matches[0]))
    sm_tokens={x['trace_id']:x for x in old_token['inputs'] if x['trace_id'] in tids}
    need(len(sm_tokens)==12,'Engineering token coverage missing')
    hist={}
    historical_files=[]
    for model in MODELS:
        hist[model]={}
        for split in sorted({x['split'] for x in smoke}):
            item=e3['source_files'][model+'/historical_'+split]; path=verify(item); historical_files.append(item)
            for x in rows(path):
                if x['trace_id'] in tids:
                    need(x['trace_id'] not in hist[model] and isinstance(x['raw_prediction'],str),'Historical duplicate/bad output')
                    hist[model][x['trace_id']]=x['raw_prediction']
        need(len(hist[model])==12,'Historical engineering coverage incomplete')
    return {'plan':p,'inputs':inputs,'refs':{r['trace_id']:r for r in refs},'groups':groups,
            'tokens':{t['trace_id']:t for t in tokens},'helpers':h,'plan_dir':folder,
            'reference_texts':{r['trace_id']:r['messages'][2]['content'] for r in candidate},
            'smoke_reference_texts':{t:json.dumps(r['label'],ensure_ascii=False,separators=(',',':')) for t,r in sr.items()},
            'smoke_inputs':smoke,'smoke_refs':sr,'smoke_tokens':sm_tokens,'historical_smoke':hist,
            'engineering_sources':list(e3['prepared_files'].values())+[matches[0]]+historical_files}

def implementation_files(helper_dir=None):
    here=Path(__file__).resolve().parent; hd=Path(helper_dir or here).resolve()
    out={name:info(here/name) for name in NEW_FILES+['A5_N1_freeze_design.py','A5_N1_build_feasibility.py','A5_N1_check_sources_and_tokens_v5.py']}
    for _,(name,h) in LEGACY.items():
        item=info(hd/name); need(item['sha256']==h,'Legacy helper mismatch'); out[name]=item
    return out

def validate_saved(ctx,value,model,condition,row):
    tid=row['trace_id']; token=ctx['tokens'][tid]
    for k,v in {'config_hash':ctx['config_hash'],'model':model,'condition':condition,'trace_id':tid,
                'prompt_sha256':token['prompt_sha256'],'input_ids_sha256':token['input_ids_sha256']}.items():
        need(value.get(k)==v,'Saved sample identity mismatch: '+k+'/'+tid)
    raw=value.get('raw_prediction'); g=value.get('generation'); need(isinstance(raw,str) and isinstance(g,dict),'Missing raw output')
    need(g.get('raw_prediction')==raw,'Saved raw fields differ'); ids=g.get('new_tokens')
    need(isinstance(ids,list) and 0<len(ids)<=256 and all(type(i) is int and i>=0 for i in ids),'Invalid generated token IDs')
    need(type(g.get('token_count')) is int and g['token_count']==len(ids),'Token count mismatch')
    need(type(g.get('hit_max_new_tokens')) is bool and g['hit_max_new_tokens']==(len(ids)>=256),'Token-limit flag mismatch')
    need(type(g.get('seconds')) in (int,float) and math.isfinite(g['seconds']) and g['seconds']>=0,'Bad timing field')

def completed_results(ctx):
    from A5_N1_runtime import validate_saved as validate_complete_sample
    out=ctx['out']; all_results={}; expected={r['trace_id']+'.json' for r in ctx['inputs']}
    for model in MODELS:
        all_results[model]={}
        for condition in CONDITIONS:
            folder=out/'results'/model/condition; receipt=read(folder/'complete.json')
            need(receipt['status']=='COMPLETE','Incomplete job marker')
            need(receipt['config_hash']==ctx['config_hash'] and receipt['model']==model and receipt['condition']==condition,'Completion identity mismatch')
            need(receipt['count']==768 and receipt['all_scalings_restored'] is True,'Incomplete job')
            need(set(receipt['files_sha256'])==expected,'Incomplete/extra receipt samples')
            need({p.name for p in folder.glob('*.json')}-{ 'complete.json'}==expected,'Missing/extra sample files')
            values={}
            for row in ctx['inputs']:
                p=folder/(row['trace_id']+'.json'); need(sha(p)==receipt['files_sha256'][p.name],'Completed result changed')
                v=read(p); validate_saved(ctx,v,model,condition,row); values[row['trace_id']]=v
                validate_complete_sample(ctx,v,model,condition,row,ctx['tokens'][row['trace_id']])
            all_results[model][condition]=values
    return all_results

def check_engineering(ctx):
    reports={}
    for model in MODELS:
        folder=ctx['out']/'engineering'/model; receipt=read(folder/'complete.json')
        need(receipt['config_hash']==ctx['config_hash'] and receipt['model']==model,'Engineering receipt identity changed')
        need('report.json' in receipt['files_sha256'],'No engineering report receipt')
        for rel,h in receipt['files_sha256'].items():
            p=(folder/rel).resolve(); need(p.is_relative_to(folder.resolve()),'Unsafe engineering receipt path')
            need(sha(p)==h,'Engineering output changed: '+rel)
        r=read(folder/'report.json')
        need(r['status']=='N1_ENGINEERING_PASS' and r['config_hash']==ctx['config_hash'] and r['model']==model,'Engineering did not pass')
        need(r['adapter_files_unchanged'] is True,'Adapter changed during engineering')
        reports[model]=r
    return reports

def verify_base(ctx):
    identity=ctx['plan']['model_identity']; base=Path(identity['model_path']); stats={}
    need(len(identity['base_weights'])==5,'Expected five base shards')
    for i,(name,item) in enumerate(identity['base_weights'].items(),1):
        p=base/name; before=p.stat(); print(f'Checking base identity {i}/5: {name}',flush=True)
        need(sha(p)==item['sha256'],'Base weight content changed: '+name); after=p.stat()
        need((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Base changed while hashing')
        stats[name]={'bytes':after.st_size,'mtime_ns':after.st_mtime_ns}
    return stats

def check_base_stats(ctx,stats):
    base=Path(ctx['plan']['model_identity']['model_path'])
    need(set(stats)==set(ctx['plan']['model_identity']['base_weights']),'Base guard incomplete')
    for name,x in stats.items():
        s=(base/name).stat(); need(s.st_size==x['bytes'] and s.st_mtime_ns==x['mtime_ns'],'Base changed since fresh hash: '+name)

def load_context(out,verify_sources=True):
    out=Path(out).resolve(); envelope=read(out/'run_config.json'); cfg=envelope['configuration']
    ch=digest(cfg); need(ch==envelope['config_hash'],'Configuration hash mismatch')
    need(cfg['plan_hash']==PLAN_HASH and cfg['stage']=='N1_FROZEN_EXECUTION','Unexpected execution plan')
    for item in cfg['implementation_files'].values(): verify(item)
    need(Path(cfg['implementation_files']['A5_N1_execution_common.py']['path']).resolve()==Path(__file__).resolve(),'Loaded common is not the bound file')
    h=helpers(cfg['helper_dir']); ctx=load_plan(cfg['plan_dir'],h,verify_sources)
    for item in cfg['engineering_sources']: verify(item)
    need(cfg['engineering_trace_ids']==[r['trace_id'] for r in ctx['smoke_inputs']],'Engineering selection drift')
    ctx.update(config=cfg,config_hash=ch,out=out)
    return ctx

def self_tests():
    names=[]
    def reject(name,fn):
        try: fn()
        except (ValueError,KeyError,TypeError): names.append(name)
        else: raise AssertionError(name+' did not reject')
    ctx={'config_hash':'C','tokens':{'t':{'prompt_sha256':'P','input_ids_sha256':'I'}}}; row={'trace_id':'t'}
    v={'config_hash':'C','model':'seed44','condition':'clean','trace_id':'t','prompt_sha256':'P','input_ids_sha256':'I',
       'raw_prediction':'not json','generation':{'raw_prediction':'not json','new_tokens':[1,2],'token_count':2,'hit_max_new_tokens':False,'seconds':0.1}}
    validate_saved(ctx,v,'seed44','clean',row); names.append('malformed_model_output_retained')
    for key in ('config_hash','model','condition','trace_id','prompt_sha256','input_ids_sha256'):
        b=copy.deepcopy(v); b[key]='bad'; reject('identity_'+key,lambda b=b:validate_saved(ctx,b,'seed44','clean',row))
    for key,bad in [('new_tokens',[]),('new_tokens',[True]),('token_count',3),('hit_max_new_tokens',True),('seconds',float('nan')),('raw_prediction','different')]:
        b=copy.deepcopy(v); b['generation'][key]=bad; reject('generation_'+key,lambda b=b:validate_saved(ctx,b,'seed44','clean',row))
    b=copy.deepcopy(v); b['generation'].update(new_tokens=[1]*256,token_count=256,hit_max_new_tokens=True)
    validate_saved(ctx,b,'seed44','clean',row); names.append('budget_hit_retained')
    return {'passed':len(names),'cases':names}
