"""Pinned sources, receipts and append-only outcome records for Qwen formal work."""
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

BASE = Path(os.environ.get('EXPERIMENT_ROOT', './experiment_workspace'))
ENV = BASE/'qwen4_gguf_env_v1'
PLAN = BASE/'qwen4_gguf_plan_tftm1nx1'
PLAN_HASH = '9d52d706d4694cb0819d58dc2af7e837d6edad4f22ac2fec5b29144178ae051e'
PIN06 = '95bc80ceafd995cdf1e276db1c2323e896616216d8e6773d5fa8c8d05b2299e7'
HERE = Path(__file__).resolve().parent
BIND = BASE/'qwen4_gguf_07_binding_v1'
PREFLIGHT = BASE/'qwen4_gguf_07_runner_preflight_v1'
RUN = BASE/'qwen4_gguf_formal_v1'
CONDITIONS = ['qwen4_gguf_unadapted']+[f'qwen4_gguf_sft_seed{s}' for s in (101,102,103)]
SPLITS = {'test_id':360,'test_family_ood':1200,'n1_structural':768,'n1_schema_explicit':768}


def need(ok, message):
    if not ok: raise RuntimeError(message)


def stable(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value): return hashlib.sha256(stable(value).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def loads(text):
    def unique(pairs):
        result={}
        for k,v in pairs:
            need(k not in result,'Duplicate JSON key: '+k)
            result[k]=v
        return result
    return json.loads(text,object_pairs_hook=unique,
        parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))


def read(path): return loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    path=Path(path)
    need(not path.exists(),'Refusing to overwrite: '+str(path))
    # Same-filesystem atomic publish; caller holds the experiment lock.
    fd,tmp=tempfile.mkstemp(prefix='pending_',suffix='.tmp',dir=path.parent)
    with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as f:
        f.write(stable(value)+'\n');f.flush();os.fsync(f.fileno())
    need(not path.exists(),'Output appeared during save')
    os.replace(tmp,path)


def append(path,value):
    with Path(path).open('ab') as f:
        f.write((stable(value)+'\n').encode());f.flush();os.fsync(f.fileno())


def rows(path, repair=False):
    path=Path(path)
    if not path.exists(): return []
    result=[];end=0
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                need(repair,'Partial JSONL tail: '+str(path))
                fd,backup=tempfile.mkstemp(prefix='partial_tail_',suffix='.bin',dir=path.parent)
                with os.fdopen(fd,'wb') as b:
                    b.write(line);b.flush();os.fsync(b.fileno())
                print('[resume] partial tail preserved:',backup,flush=True)
                break
            need(line.strip(),'Blank JSONL row')
            result.append(loads(line.decode('utf-8')));end+=len(line)
        else: return result
    with path.open('r+b') as f:
        f.truncate(end);f.flush();os.fsync(f.fileno())
    return result


def child(root,name):
    need(isinstance(name,str) and name and '\\' not in name and ':' not in name,'Bad receipt path')
    p=Path(name)
    need(not p.anchor and all(s not in ('','..','.') for s in name.split('/')),'Unsafe receipt path')
    root=Path(root).resolve(strict=True);path=root
    for part in p.parts:
        path=path/part
        need(not path.is_symlink(),'Linked artifact: '+name)
    need(path.is_file() and path.resolve().is_relative_to(root),'Missing/outside artifact: '+name)
    return path


def verify_map(root,mapping):
    need(isinstance(mapping,dict) and mapping,'Empty artifact map')
    for name,h in mapping.items(): need(sha(child(root,name))==h,'Artifact changed: '+name)


def files(root,exclude=()):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and p.relative_to(root).as_posix() not in exclude and not p.name.endswith('.tmp')}


def module(path,name,pin=None):
    path=Path(path)
    need(path.is_file() and not path.is_symlink(),'Missing/linked source: '+str(path))
    if pin: need(sha(path)==pin,'Source changed: '+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj


def package():
    manifest=read(HERE/'package_manifest.json')
    verify_map(HERE,manifest['files_sha256'])
    return sha(HERE/'package_manifest.json')


def context():
    p06=module(BASE/'QWEN4_GGUF_06_freeze_plan.py','qwen07_prior06',PIN06)
    envelope=read(PLAN/'plan.json');receipt=read(PLAN/'freeze_complete.json')
    need(envelope['plan_hash']==digest(envelope['plan'])==receipt['plan_hash']==PLAN_HASH,'Scientific plan changed')
    need(receipt['status']==p06.STATUS and receipt['script_sha256']==PIN06,'Plan receipt differs')
    verify_map(PLAN,receipt['files_sha256'])
    plan=envelope['plan']
    verify_map(PLAN,plan['artifact_files_sha256'])
    for path,h in plan['source_files_sha256'].items():need(sha(path)==h,'Plan source changed: '+path)
    p05=p06.load_prior();p03,p04=p05.modules()
    for name,v in plan['runtime']['versions'].items():need(version(name)==v,'Runtime version changed: '+name)
    need(p03.verify_download(False,'binding')==read(p06.REAL/'gguf_before.json'),'GGUF metadata changed')
    return SimpleNamespace(p06=p06,p05=p05,p04=p04,p03=p03,plan=plan)


def binding(ctx=None,require_ready=False):
    package_hash=package();ctx=ctx or context()
    complete=read(BIND/'binding_complete.json');b=read(BIND/'binding.json')
    need(complete['status']=='QWEN07_CPU_BINDING_COMPLETE_RUNNER_PREFLIGHT_PENDING','Wrong binding status')
    verify_map(BIND,complete['files_sha256'])
    need(b['plan_hash']==PLAN_HASH and b['package_manifest_sha256']==package_hash,'Implementation binding differs')
    need(b['plan_file_sha256']==sha(PLAN/'plan.json'),'Plan file changed')
    verify_map(BIND,b['cached_artifacts_sha256'])
    need(b['runtime_versions']=={k:version(k) for k in b['runtime_versions']},'Bound environment changed')
    if require_ready:
        ready=read(PREFLIGHT/'preflight_complete.json')
        need(ready['status']=='QWEN07_FORMAL_RUNNER_PREFLIGHT_PASS' and ready['binding_sha256']==sha(BIND/'binding.json'),
             'Actual formal runner has not passed preflight')
        verify_map(PREFLIGHT,ready['files_sha256'])
    return ctx,b,sha(BIND/'binding.json')


def tokenizer(ctx):
    from transformers import AutoTokenizer
    import importlib
    p04=ctx.p04
    for name,h in p04.SOURCE_PINS.items():need(sha(p04.MODEL/name)==h,'Tokenizer source changed')
    tok=AutoTokenizer.from_pretrained(str(p04.MODEL),local_files_only=True,trust_remote_code=True)
    mod=importlib.import_module(type(tok).__module__)
    need(sha(mod.__file__)==p04.SOURCE_PINS['tokenization_qwen4.py'],'Dynamic tokenizer source differs')
    enc=mod.Qwen4ChatEncoder(tok)
    need(sha(importlib.import_module(type(enc).__module__).__file__)==p04.SOURCE_PINS['encoding_qwen4.py'],
         'Dynamic encoder source differs')
    return tok,enc


def prepare_cache(ctx,out):
    tok,enc=tokenizer(ctx);train_dev={}
    for split,count in (('train',1626),('dev',360)):
        source=ctx.p04.DATA/'protocol-state-tracking/datasets/protocol_state_tracking_v1/chat/compact_delta'/(split+'.jsonl')
        originals={r['trace_id']:r for r in rows(source)}
        audited=rows(ctx.p05.AUDIT/(split+'_token_audit.jsonl'))
        need(len(originals)==len(audited)==count,'Train/dev coverage differs')
        train_dev[split]=[]
        for r in audited:
            orig=originals[r['trace_id']]
            encoded=ctx.p04.encode_row(tok,enc,{'messages':orig['messages'][:2],'gold_text':orig['messages'][-1]['content']},set())
            need({k:digest(v) for k,v in encoded.items()}==r['token_hashes'],'Fresh token/mask replay failed')
            train_dev[split].append(dict(r,prompt_ids=encoded['prompt_ids']))
        save(out/(split+'_tokens.json'),train_dev[split])
        print(f'[CPU] Fresh {split} token/mask replay {count}/{count} PASS',flush=True)
    inputs=rows(PLAN/'evaluation_inputs.jsonl');refs=rows(PLAN/'evaluation_references.jsonl')
    need(len(inputs)==len(refs)==3096,'Evaluation binding coverage differs')
    audits={s:{r['trace_id']:r for r in rows(ctx.p05.AUDIT/(s+'_token_audit.jsonl'))} for s in SPLITS}
    evals=[];references=[]
    helper=ctx.p04.load_helper('qwen07_reference',BASE/'A5_R0_10_reference_helpers.py',
                               ctx.p04.HELPERS['A5_R0_10_reference_helpers.py'],{})
    for inp,ref in zip(inputs,refs):
        need(all(inp[k]==ref[k] for k in ('split','trace_id','protocol_id','pair_id','actual_length')),'Reference IDs differ')
        msg=ctx.p04.inference_messages(inp['messages'])
        ids=tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,reasoning_effort='off',truncation=False,padding=False)
        ids=list(ids)
        expected=audits[inp['split']][inp['trace_id']]
        need(digest(msg)==expected['messages_sha256'] and digest(ids)==expected['token_hashes']['prompt_ids'],
             'Fresh evaluation prompt differs')
        need(0<len(ids)<=512 and all(type(i)is int for i in ids),'Invalid input IDs/cap')
        evals.append({k:inp[k] for k in ('split','trace_id','protocol_id','pair_id','actual_length')}|{'prompt_ids':ids})
        text=msg[1]['content']
        if inp['split']=='n1_schema_explicit':
            suffix='\n\n'+ctx.p04.INSTRUCTION;need(text.endswith(suffix),'Schema suffix differs');text=text[:-len(suffix)]
        protocol,events=helper.parse_user(text,inp['protocol_id'])
        need(helper.replay(protocol,events)==ref['gold'],'Reference replay differs')
        references.append(dict(ref,initial_state=protocol['initial_state']))
    save(out/'evaluation_tokens.json',evals)
    save(out/'scoring_references.json',references)
    print('[CPU] Fresh evaluation prompt replay3096/3096 PASS; reference answers separate',flush=True)
    return train_dev,evals


def seed_dir(seed):
    need(seed in (101,102,103),'Unplanned seed')
    return RUN/f'seed{seed}'


def seed_complete(seed,binding_hash):
    folder=seed_dir(seed);receipt=read(folder/'seed_complete.json')
    need(receipt['status']=='QWEN07_FORMAL_SEED_TRAINED_FINAL_EPOCH3' and receipt['seed']==seed
         and receipt['binding_sha256']==binding_hash and receipt['completed_updates']==612,'Seed completion differs')
    verify_map(folder,receipt['files_sha256'])
    checkpoint=child(folder,receipt['final_checkpoint_receipt'])
    state_receipt=read(checkpoint)
    need(state_receipt['completed']==612 and state_receipt['seed']==seed and state_receipt['scope']=='formal'
         and state_receipt['binding_sha256']==binding_hash,'Final checkpoint identity differs')
    verify_map(checkpoint.parent,state_receipt['files_sha256'])
    return checkpoint.parent,state_receipt


def validate_raw(row,expected,condition,bhash,adapter_hash):
    need(row['schema']=='QWEN07_NATIVE_OUTPUT_V1' and row['condition_id']==condition and row['binding_sha256']==bhash,
         'Outcome binding differs')
    need(row['adapter_sha256']==adapter_hash,'Outcome adapter identity differs')
    need(all(row[k]==expected[k] for k in ('split','trace_id','protocol_id','pair_id','actual_length','prompt_ids')),
         'Outcome input differs')
    ids=row['generated_token_ids']
    need(isinstance(ids,list) and len(ids)<=512 and all(type(i)is int and 0<=i<248320 for i in ids),'Bad output IDs')
    latency=row['latency_seconds']
    need(type(latency) in (int,float) and math.isfinite(latency) and latency>=0,'Bad latency')
    if row['status']=='generated':
        need(row['error'] is None and isinstance(row['raw_prediction'],str),'Bad generated outcome')
    else:
        need(row['status']=='generation_error' and row['raw_prediction'] is None
             and isinstance(row['error'],dict),'Bad retained error outcome')
    need(type(row['budget_hit']) is bool and row['budget_hit']==(len(ids)==512),'Budget flag differs')


def verify_job(folder,expected,condition,bhash,adapter_hash):
    receipt=read(folder/'job_complete.json')
    need(receipt['status']=='QWEN07_GENERATION_JOB_COMPLETE' and receipt['binding_sha256']==bhash,'Job receipt differs')
    verify_map(folder,receipt['files_sha256'])
    records=rows(folder/'raw_outputs.jsonl')
    need(len(records)==receipt['rows']==len(expected),'Job incomplete')
    for r,e in zip(records,expected):validate_raw(r,e,condition,bhash,adapter_hash)
    return records
