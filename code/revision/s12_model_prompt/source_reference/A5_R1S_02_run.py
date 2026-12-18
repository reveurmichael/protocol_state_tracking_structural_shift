#!/usr/bin/env python3
"""Independent post-hoc prompt sensitivity; no training and no edits to old results."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import A5_R1S_01_prepare_schema as P
ROOT = Path(os.environ.get('EXPERIMENT_ROOT', './experiment_workspace'))
SPLIT = 'n1_structural'
FORMAT = 'R1S02_BINDING_V1'
PREP_SCRIPT_SHA = '0f096989a68163d95643c792be2354ea2a6cf3362c0e8d393e83e02ababcbfd8'
SOURCE_RUNTIME_SHA = '4a80fab04821a6ca686b9f3d32a9ec197bad84a72ca273330134a14c6a1b2203'
CONTROLLER_SHA = '06d8150fb5caacf65fcbcaf75591468f16dc1c0c069cdbf6663f4ff448cb7ec7'
need, read, sha, digest = P.need, P.read, P.sha, P.digest

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def setting():
    need(sys.platform == 'linux', 'Run on the existing Linux experiment server')
    need(Path(sys.prefix).resolve() == (ROOT/'revision_env_v1').resolve(strict=True),
         'Use revision_env_v1 Python')
    for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'):
        os.environ[name] = '1'
    os.environ['USE_HUB_KERNELS'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (None, ':4096:8'), 'Unexpected cuBLAS setting')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def checked(path, expected, files):
    return P.bind(Path(path), expected, files)

def existing(path, files):
    return checked(path, sha(path), files)

def command(*args):
    subprocess.run([sys.executable, '-B', '-u', *map(str,args)], check=True)

def new_json(path, value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        f.write(P.stable(value)+'\n'); f.flush(); os.fsync(f.fileno())

def unique_source(implementation, filename):
    matches = [Path(p) for p in implementation if Path(p).name == filename]
    need(len(matches)==1, 'Expected one bound implementation: '+filename)
    return matches[0]

def verify_binding(path):
    path = Path(path).resolve(strict=True)
    b = read(path)
    need(b['format']==FORMAT and b['post_hoc'] is True and b['training'] is False,
         'Wrong sensitivity binding')
    need(b['conditions']==list(P.CONDITIONS) and b['planned_outputs']==3840,
         'Fixed condition/count mismatch')
    need(b['run_dir']==str(path.parent) and path.parent != Path(b['old_run_dir']),
         'Output directory identity mismatch')
    for group in ('files_sha256','implementation_sha256'):
        for name, expected in b[group].items(): checked(name,expected,{})
    need(sha(__file__)==b['implementation_sha256'].get(str(Path(__file__).resolve())),
         'Runner changed after binding')
    need(digest(b['prediction_boundary'])==b['prediction_boundary_spec_sha256'],
         'Scoring-boundary identity changed')
    return b

def verify_tokens(b, family, inference):
    """Re-tokenize messages; neither references nor answers enter this function."""
    from transformers import AutoTokenizer
    candidates=P.jsonl(Path(b['preparation_dir'])/'candidate_inputs.jsonl')
    records=P.jsonl(b['prepared_tokens'][family])
    tok=AutoTokenizer.from_pretrained(b['model_paths'][family],local_files_only=True,trust_remote_code=False)
    need(len(candidates)==len(records)==768, 'Prompt count differs')
    inputs=[]
    for row, rec in zip(candidates,records):
        need([m['role'] for m in row['messages']]==['system','user'], 'Gold/assistant in prompt')
        for key in ('trace_id','protocol_id','pair_id'):
            need(row[key]==rec[key], 'Prompt identity mismatch')
        need(digest(row['messages'])==rec['messages_sha256'], 'Messages changed')
        text=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=list(tok(text,add_special_tokens=False,truncation=False)['input_ids'])
        direct=list(tok.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,
                                          enable_thinking=False,return_dict=False,truncation=False))
        need(text==rec['prompt'] and hashlib.sha256(text.encode()).hexdigest()==rec['prompt_sha256'],
             'Rendered prompt differs')
        need(ids==direct==rec['input_ids'] and digest(ids)==rec['input_ids_sha256']
             and len(ids)==rec['prompt_tokens']<=512, 'Token record differs or exceeds cap')
        inputs.append(inference.prepare_row_from_prompt(row['trace_id'],row['protocol_id'],row['pair_id'],ids))
    inference.validate_input_rows(inputs,SPLIT)
    return inputs

def prepare(preparation, run):
    setting()
    preparation=Path(preparation).resolve(strict=True)
    run=Path(run).resolve()
    need(run.parent==ROOT and run.name.startswith('r1s02_'), 'Use a new r1s02_ output directory under ./experiment_workspace')
    if run.exists():
        # A failed CPU preflight can be retried without rewriting its immutable binding.
        b=verify_binding(run/'binding.json')
        need(b['preparation_dir']==str(preparation),'Existing run uses a different preparation')
        if (run/'prepared_complete.json').exists():
            ready=read(run/'prepared_complete.json')
            need(ready['status']=='R1S02_CPU_PREPARED' and ready['binding_sha256']==sha(run/'binding.json'),
                 'Existing preparation receipt differs')
            print('R1S02_ALREADY_PREPARED; --run resumes saved rows.',flush=True)
            return
        need(not (run/'raw').exists(),'Missing preparation receipt but raw directory exists')
        command(HERE/'A5_R1S_02_analyze.py','--preflight','--binding',run/'binding.json')
        verify_binding(run/'binding.json')
        new_json(run/'prepared_complete.json',{'status':'R1S02_CPU_PREPARED','binding_sha256':sha(run/'binding.json'),
            'new_outputs':0,'training':False,'planned_outputs':3840,'post_hoc':True})
        print('R1S02_CPU_PREPARED; no model loaded or new outputs.',flush=True)
        return
    files={}
    checked(HERE/'A5_R1S_01_prepare_schema.py',PREP_SCRIPT_SHA,files)
    done=read(existing(preparation/'preparation_complete.json',files))
    need(done['status']=='R1S01_SCHEMA_INPUTS_AND_TOKENS_READY_RUNNER_PENDING'
         and done['ready_for_inference'] is False and done['new_predictions']==0, 'Preparation did not pass')
    for name,expected in done['files_sha256'].items(): checked(P.safe_child(preparation,name),expected,files)
    report=read(preparation/'preparation_report.json')
    need(report['old_plan_hash']==P.PLAN_HASH and report['planned_new_outputs']==3840
         and report['inputs']==768 and report['protocols']==96 and report['pairs']==384,
         'Preparation scope differs')
    for name,expected in report['source_files_sha256'].items(): checked(name,expected,files)
    old=Path(report['old_run_dir']).resolve(strict=True)
    need(old==ROOT/'r1_formal_outputs_v1' and run!=old, 'Original run path differs')
    oldanalysis=read(old/'analysis/analysis.json')
    oldjobs={c:old/'raw'/c/SPLIT/'job_binding.json' for c in P.CONDITIONS}
    oldbindings={c:read(oldjobs[c]) for c in P.CONDITIONS}
    implementation=dict(oldbindings[P.CONDITIONS[0]]['implementation_sha256'])
    need(all(j['implementation_sha256']==implementation for j in oldbindings.values()),
         'Original job implementations differ')
    for name,expected in implementation.items(): checked(name,expected,files)
    inferencepath=unique_source(implementation,'r013_inference_runtime.py')
    controllerpath=unique_source(implementation,'A5_R1_run_formal.py')
    need(sha(inferencepath)==SOURCE_RUNTIME_SHA and sha(controllerpath)==CONTROLLER_SHA,
         'Unexpected original inference/controller version')
    analyzerpath=unique_source(implementation,'A5_R1_analyze_formal_boundary_v2.py')
    boundary=analyzerpath.parent/'prediction_boundary.py'
    checked(boundary,oldanalysis['prediction_boundary']['helper_sha256'],files)
    # The old corrected analyzer locates its helper beside its own source.
    sys.path.insert(0,str(analyzerpath.parent))
    strictpath=unique_source(implementation,'A5_E0_2b_score_audit.py')
    semanticpath=unique_source(implementation,'A5_E1_run_pilot_v2.py')
    inference=load('_r1s_bound_inference',inferencepath)
    engine=load('_r1s_bound_engine',unique_source(implementation,'A5_R0_12F_runtime.py'))
    guardpath=ROOT/'r0_11_primary_plan_tnsu_9ap/source_guard.json'
    checked(guardpath,oldbindings[P.CONDITIONS[0]]['source_guard_sha256'],files)
    guard=read(guardpath)
    for name,expected in guard.items(): checked(name,expected,files)
    fdir=ROOT/'r0_12f_training_9dmnpvsm'
    for filename,key in [('preflight_complete.json','f_preflight_receipt_sha256'),
                         ('runtime_binding.json','f_preflight_binding_sha256')]:
        checked(fdir/filename,oldbindings[P.CONDITIONS[0]][key],files)
    freceipt=read(fdir/'preflight_complete.json')
    for name,expected in freceipt['files_sha256'].items(): checked(P.safe_child(fdir,name),expected,files)
    checked(fdir/'numerical_policy_amendment.json',oldbindings[P.CONDITIONS[0]]['numerical_policy_amendment_sha256'],files)
    capacities={}
    for family in ('gemma31b','gemma12b'):
        cap=ROOT/(f'r1_capacity_{family}_20261205_170358')/'capacity_receipt.json'
        familyjob=oldbindings[family+'_unadapted']
        checked(cap,familyjob['model_generation_capacity_sha256'],files)
        inference.validate_model_capacity_receipt(cap,familyjob,family)
        capacities[family]=str(cap)
    # No tensor deserialization here. The verifier checks final checkpoint manifests and byte hashes.
    for condition in P.CONDITIONS:
        j=oldbindings[condition]
        if condition.startswith('gemma31b'):
            seed=101 if condition.endswith('unadapted') else int(condition.rsplit('seed',1)[1])
            training=None if condition.endswith('unadapted') else ROOT/f'r1_formal_seed{seed}_attempt01'
            adapter=None if training is None else training/'checkpoints/update_0612/adapter'
            tr=None if training is None else training/'training_complete.json'
            inference.verify_31b_training_artifacts(engine,condition,seed,adapter,tr,j)
            if training is not None:
                for p in (tr,training/'training_report.json',adapter.parent/'checkpoint_complete.json',
                          adapter.parent/'checkpoint_metadata.json',adapter/'adapter_model.safetensors',adapter/'adapter_config.json'):
                    existing(p,files)
    existing(ROOT/'r0_05_gemma12b_6lf3m9_c/report.json',files)
    checked(ROOT/'A5_R0_05_gemma12b_preflight.py',inference.GEMMA12B_SOURCE_SHA256,files)
    for name in ('A5_R1S_01_prepare_schema.py','A5_R1S_02_run.py','A5_R1S_02_analyze.py'):
        path=(HERE/name).resolve(strict=True)
        implementation[str(path)]=sha(path)
    spec=oldanalysis['prediction_boundary']
    b={'format':FORMAT,'post_hoc':True,'training':False,
       'study_type':'Schema-explicit prompt sensitivity after observing original R1 outcomes; descriptive only',
       'interpretation':'The added contract also clarifies output semantics. It does not isolate a purely syntactic causal effect.',
       'root':str(ROOT),'run_dir':str(run),'preparation_dir':str(preparation),'old_run_dir':str(old),
       'conditions':list(P.CONDITIONS),'planned_outputs':3840,'old_plan_hash':P.PLAN_HASH,
       'old_analyzer_path':str(analyzerpath),'old_analyzer_sha256':sha(analyzerpath),
       'boundary_helper_path':str(boundary),'boundary_helper_sha256':sha(boundary),
       'strict_scorer_path':str(strictpath),'strict_scorer_sha256':sha(strictpath),
       'semantic_scorer_path':str(semanticpath),'semantic_scorer_sha256':sha(semanticpath),
       'prediction_boundary':spec,'prediction_boundary_spec_sha256':digest(spec),'source_guard':guard,
       'files_sha256':files,'implementation_sha256':implementation,
       'prepared_tokens':{f:str(preparation/(f+'_prompt_tokens.jsonl')) for f in ('gemma31b','gemma12b')},
       'model_paths':{f:spec['models'][f]['path'] for f in ('gemma31b','gemma12b')},
       'old_job_bindings':{c:str(p) for c,p in oldjobs.items()},'capacity_paths':capacities,
       'inference_runtime_path':str(inferencepath),'controller_path':str(controllerpath),
       'decoder':inference.DECODER,'protocols':96,'pairs':384,'bootstrap_draws':50000,'bootstrap_seed':2026120601,
       'technical_failure_policy':'Persist technical-error rows and stop. An explicit resume continues at the next row; errors remain in all fixed denominators. Never retry a saved answer or error.',
       'partial_line_policy':'Preserve incomplete tail bytes in a separate file before truncating only the uncommitted tail; retain every complete record.',
       'created_utc':P.datetime.now(P.timezone.utc).isoformat()}
    for family in ('gemma31b','gemma12b'):
        inputs=verify_tokens(b,family,inference)
        print('[CPU inputs]',family,len(inputs),'max_tokens',max(len(r['prompt_ids']) for r in inputs),flush=True)
    run.mkdir()
    new_json(run/'binding.json',b)
    verify_binding(run/'binding.json')
    command(HERE/'A5_R1S_02_analyze.py','--preflight','--binding',run/'binding.json')
    verify_binding(run/'binding.json')
    new_json(run/'prepared_complete.json',{'status':'R1S02_CPU_PREPARED','binding_sha256':sha(run/'binding.json'),
        'new_outputs':0,'training':False,'planned_outputs':3840,'post_hoc':True})
    print('R1S02_CPU_PREPARED; next: --run; no model loaded and no new output generated.',flush=True)

def read_prefix(path, inputs, inference, condition, recover=False):
    """All complete records are immutable. Only an interrupted final byte fragment is recoverable."""
    path=Path(path)
    if not path.exists(): return []
    need(not path.is_symlink(), 'Raw output is linked')
    rows=[]; valid_end=0; fragment=b''
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                fragment=line; break
            need(line.strip(), 'Blank complete raw line')
            row=P.loads(line.decode('utf-8'))
            inference.validate_raw_record(row,condition,SPLIT)
            need(len(rows)<len(inputs), 'Too many output records')
            for key in ('trace_id','protocol_id','pair_id'):
                need(row[key]==inputs[len(rows)][key], 'Saved output order/identity mismatch')
            need(len(row['generated_token_ids'])<=512, 'Saved output exceeds cap')
            rows.append(row); valid_end+=len(line)
    if fragment:
        need(recover,'Incomplete tail; resume under the runner lock to preserve/recover it')
        tail=path.with_name('interrupted_tail_'+str(time.time_ns())+'.bin')
        with tail.open('xb') as f:f.write(fragment); f.flush(); os.fsync(f.fileno())
        with path.open('r+b') as f:f.truncate(valid_end); f.flush(); os.fsync(f.fileno())
        print('[resume] Preserved incomplete tail:',tail,flush=True)
    return rows

def stream_rows(path, inputs, inference, condition, generate, existing_rows):
    rows=list(existing_rows)
    with Path(path).open('a',encoding='utf-8',newline='\n') as f:
        for row in inputs[len(rows):]:
            try:
                result=generate(row)
            except Exception as exc:
                result=inference.generation_error_record(condition,SPLIT,row,exc)
                if not result['error_message']:result['error_message']=type(exc).__name__
                inference.validate_raw_record(result,condition,SPLIT)
                f.write(P.stable(result)+'\n'); f.flush(); os.fsync(f.fileno())
                print('[technical error retained]',condition,row['trace_id'],type(exc).__name__,flush=True)
                raise
            inference.validate_raw_record(result,condition,SPLIT)
            need(all(result[k]==row[k] for k in ('trace_id','protocol_id','pair_id')), 'Generated identity changed')
            f.write(P.stable(result)+'\n'); f.flush(); os.fsync(f.fileno())
            rows.append(result)
            if len(rows)==1 or len(rows)%16==0 or len(rows)==len(inputs):
                recent=[r['latency_seconds'] for r in rows[-16:] if r['status']=='generated']
                avg=sum(recent)/len(recent) if recent else 0
                print(f'[{condition}] {len(rows)}/{len(inputs)} recent_seconds_per_row={avg:.2f} remaining_this_condition_minutes={(len(inputs)-len(rows))*avg/60:.1f}',flush=True)
    return rows

@contextmanager
def lock_file(path):
    import fcntl
    need(not Path(path).is_symlink(),'Linked lock file')
    with Path(path).open('a') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('Another run holds the lock: '+str(path)) from exc
        yield

def verify_done(folder, condition, binding_sha, inputs, inference):
    receipt=read(folder/'job_complete.json')
    need(receipt['status']=='R1S02_JOB_COMPLETE' and receipt['binding_sha256']==binding_sha
         and receipt['condition_id']==condition and receipt['row_count']==768,
         'Job completion differs')
    raw=folder/'raw_outputs.jsonl'
    need(receipt['raw_outputs_sha256']==sha(raw),'Completed raw bytes changed')
    checked(P.safe_child(folder,receipt['runtime_report_path']),receipt['runtime_report_sha256'],{})
    rows=read_prefix(raw,inputs,inference,condition)
    need(len(rows)==768,'Completed job count differs')
    return receipt

def worker(binding_path,condition):
    setting()
    b=verify_binding(binding_path); run=Path(b['run_dir'])
    need(condition in P.CONDITIONS,'Unknown condition')
    prep=read(run/'prepared_complete.json')
    need(prep['status']=='R1S02_CPU_PREPARED' and prep['binding_sha256']==sha(binding_path),'CPU preparation incomplete')
    inference=load('_r1s_worker_inference',b['inference_runtime_path'])
    family='gemma31b' if condition.startswith('gemma31b') else 'gemma12b'
    inputs=verify_tokens(b,family,inference)
    folder=run/'raw'/condition/SPLIT
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'job_complete.json').exists():
        verify_done(folder,condition,sha(binding_path),inputs,inference)
        print('[skip complete]',condition,flush=True); return
    with lock_file(ROOT/'.r0_05_gpu.lock'),lock_file(folder/'generation.lock'):
        rows=read_prefix(folder/'raw_outputs.jsonl',inputs,inference,condition,recover=True)
        oldjob=read(b['old_job_bindings'][condition])
        inference.validate_model_capacity_receipt(b['capacity_paths'][family],oldjob,family)
        controller=load('_r1s_worker_controller',b['controller_path'])
        _,engine,policy,_,ctx,_=controller.load_gpu_context(b['inference_runtime_path'])
        from importlib.metadata import version
        need({name:version(name) for name in inference.GEMMA12B_VERSIONS}==inference.GEMMA12B_VERSIONS,
             'Inference environment versions changed')
        import torch
        need(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(12,0),'Expected available RTX5090')
        need(torch.cuda.memory_allocated(0)<1024**3,'Another model remains in this process')
        seed=101 if condition.endswith('unadapted') else int(condition.rsplit('seed',1)[1])
        train=None if condition.endswith('unadapted') else ROOT/f'r1_formal_seed{seed}_attempt01'
        adapter=None if train is None else train/'checkpoints/update_0612/adapter'
        tr=None if train is None else train/'training_complete.json'
        def identity():
            if family=='gemma31b':
                return inference.verify_31b_condition_identity(engine,ctx,condition,seed,adapter,tr,oldjob)
            value=inference.gemma12b_identity_binding(Path(b['model_paths'][family]),
                ROOT/'r0_05_gemma12b_6lf3m9_c/report.json',ROOT/'A5_R0_05_gemma12b_preflight.py')
            need(value==oldjob['model_identity_sha256']==oldjob['base_model_identity_sha256'],'12B model identity changed')
            return value
        print('[identity before]',condition,flush=True)
        identity_before=identity()
        runtime=None; report={'scope':'R1S02_POST_HOC_SCHEMA_SENSITIVITY','condition_id':condition}
        with policy.strict_math_policy(torch,report):
            try:
                if len(rows)<768:
                    if family=='gemma31b':
                        runtime=engine.Runtime(ctx['plan'],ctx['prior31'],report)
                        runtime.load(seed=seed,adapter_dir=adapter)
                        eos=list(runtime.model.generation_config.eos_token_id)
                    else:
                        model,tok,eos=inference._load_12b_evaluation_model(torch,Path(b['model_paths'][family]))
                        runtime=inference.Gemma12BEvaluationRuntime(torch,model,tok,policy)
                        del model,tok
                    need(eos==oldjob['eos_token_ids'],'Loaded EOS differs')
                    rows=stream_rows(folder/'raw_outputs.jsonl',inputs,inference,condition,
                        lambda row:inference.greedy_generate_one(runtime,runtime.tokenizer,row,eos,condition,SPLIT),rows)
            finally:
                if runtime is not None and runtime.model is not None:runtime.release()
                print('[identity after]',condition,flush=True)
                need(identity()==identity_before,'Model/adapter bytes changed during inference')
        need(len(rows)==768,'Incomplete output')
        verify_binding(binding_path)
        # Interrupted completion must not overwrite an earlier attempt report.
        runtime_report=folder/('runtime_report_'+str(time.time_ns())+'.json')
        new_json(runtime_report,report)
        new_json(folder/'job_complete.json',{'status':'R1S02_JOB_COMPLETE','condition_id':condition,
            'binding_sha256':sha(binding_path),'raw_outputs_sha256':sha(folder/'raw_outputs.jsonl'),
            'runtime_report_path':runtime_report.name,'runtime_report_sha256':sha(runtime_report),'row_count':768,
            'technical_error_rows':sum(r['status']=='generation_error' for r in rows),'post_hoc':True})
        print('R1S02_JOB_COMPLETE',condition,flush=True)

def run_queue(run):
    setting(); run=Path(run).resolve(strict=True); binding_path=run/'binding.json'
    with lock_file(run/'queue.lock'):
        b=verify_binding(binding_path)
        ready=read(run/'prepared_complete.json')
        need(ready['status']=='R1S02_CPU_PREPARED' and ready['binding_sha256']==sha(binding_path),'Preparation incomplete')
        for index,condition in enumerate(P.CONDITIONS,1):
            print(f'=== R1S02 {index}/5: {condition} ===',flush=True)
            command(__file__,'--worker',condition,'--run-dir',run)
        items=[]
        for condition in P.CONDITIONS:
            folder=run/'raw'/condition/SPLIT
            done=read(folder/'job_complete.json')
            items.append({'condition_id':condition,'split':SPLIT,'path':(folder/'raw_outputs.jsonl').relative_to(run).as_posix(),
                'sha256':sha(folder/'raw_outputs.jsonl'),'rows':768,
                'job_complete_path':(folder/'job_complete.json').relative_to(run).as_posix(),
                'job_complete_sha256':sha(folder/'job_complete.json')})
            need(done['raw_outputs_sha256']==items[-1]['sha256'] and done['binding_sha256']==sha(binding_path),
                 'Completed job changed')
        manifest={'format':'R1S02_OUTPUTS_MANIFEST_V1','binding_sha256':sha(binding_path),'items':items,'post_hoc':True}
        mp=run/'outputs_manifest.json'
        if mp.exists():need(read(mp)==manifest,'Existing manifest differs')
        else:new_json(mp,manifest)
        analysis_dir=run/'analysis'
        pointer=run/'analysis_location.json'
        if pointer.exists():
            location=read(pointer)
            need(location['binding_sha256']==sha(binding_path),'Analysis pointer binding differs')
            analysis_dir=Path(location['path'])
            analysis_dir.resolve(strict=True).relative_to(run)
        if (analysis_dir/'analysis_complete.json').exists():
            receipt=read(analysis_dir/'analysis_complete.json')
            need(receipt['status']=='R1S02_SCHEMA_SENSITIVITY_ANALYZED'
                 and receipt['binding_sha256']==sha(binding_path)
                 and receipt['outputs_manifest_sha256']==sha(mp),'Existing analysis completion differs')
            for rel,expected in receipt['files_sha256'].items():checked(P.safe_child(analysis_dir,rel),expected,{})
        else:
            if analysis_dir.exists():
                # Keep partial analysis and select a fresh directory (CPU only).
                analysis_dir=run/('analysis_attempt_'+str(time.time_ns()))
            command(HERE/'A5_R1S_02_analyze.py','--binding',binding_path,'--outputs-manifest',mp,'--output-dir',analysis_dir)
        final_receipt=read(analysis_dir/'analysis_complete.json')
        need(final_receipt['status']=='R1S02_SCHEMA_SENSITIVITY_ANALYZED'
             and final_receipt['binding_sha256']==sha(binding_path)
             and final_receipt['outputs_manifest_sha256']==sha(mp)
             and final_receipt['new_output_rows']==3840,'Final analysis receipt incomplete')
        for rel,expected in final_receipt['files_sha256'].items():checked(P.safe_child(analysis_dir,rel),expected,{})
        if not pointer.exists():new_json(pointer,{'path':str(analysis_dir),'binding_sha256':sha(binding_path)})
        print('R1S02_ALL_5_EVALUATIONS_AND_ANALYSIS_COMPLETE',flush=True)
        print('Summary:',analysis_dir/'summary.txt',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--worker',choices=P.CONDITIONS)
    ap.add_argument('--preparation-dir',type=Path,default=ROOT/'r1s01_schema_prepare_wd077i_a')
    ap.add_argument('--run-dir',type=Path,default=ROOT/'r1s02_schema_outputs_v1')
    args=ap.parse_args()
    if args.prepare:prepare(args.preparation_dir,args.run_dir)
    elif args.run:run_queue(args.run_dir)
    else:worker(args.run_dir/'binding.json',args.worker)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('R1S02_STOPPED:',type(exc).__name__,str(exc),flush=True)
        print('All original results and saved new rows are retained. No retraining, silent repair, or decoder fallback.',flush=True)
        traceback.print_exc(); raise SystemExit(1)
