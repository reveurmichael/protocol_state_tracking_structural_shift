"""Runtime engineering preflight for the prepared E3 original-task backtest.

Explicit --run-preflight starts two sequential GPU subprocesses, 12 inputs each.
There is no full-backtest execution mode. Existing plans/results stay immutable.
Uses frozen E2 model loading, projection scaling and observation helpers.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
from importlib import metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HELPERS = {
    'A5_E3_prepare_original_backtest.py': '24e82044f63e7c9e410eaf1046952e9a6c35bf0e5b02a5e52e1875fb709685fa',
    'A5_E2_run_confirmation.py': '6d2784cd30b7c55ed2f305c1b7191202a79ae6d12790848daf3dbb82ef9d17f9',
    'A5_E2_scan_projections.py': '6f8bd5fe09de7106b5142d3a2605523aee736a22d378c0a1c067040bdfc2cd60',
    'A5_E2_scan_layer_groups.py': 'd416ad17b9713128cd296b30f312c2a3957e73875b172b11af0c4e4603d794c5',
    'A5_E1_run_pilot_v2.py': 'bc880a17bcef153bae777292244e8702a91eb292e0b9ceb0b3cb13749e596473',
    'A5_E0_3_runtime_check_v2.py': '029d6fddc706f13a40ea89b46c60c7b5ec4e32392e7d819bb6c9e81ea2e99f12',
    'A5_E0_2b_score_audit.py': 'd162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060',
}
PHASES = ('clean', 'repeat', 'noop', 'target_off', 'target_off_repeat', 'restored')
MODELS = ('seed44', 'seed46')


def need(ok, text):
    if not ok: raise ValueError(text)


def stable(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def object_hash(x):
    return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def load(name, filename):
    path = HERE/filename
    need(path.is_file() and sha(path) == HELPERS[filename], 'Frozen helper identity changed: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def helpers():
    prep = load('e3_prep', 'A5_E3_prepare_original_backtest.py')
    old = load('e3_old', 'A5_E1_run_pilot_v2.py')
    runtime = load('e3_runtime', 'A5_E0_3_runtime_check_v2.py')
    scorer = load('e3_scorer', 'A5_E0_2b_score_audit.py')
    scan = load('e3_scan', 'A5_E2_scan_layer_groups.py')
    projection = load('e3_projection', 'A5_E2_scan_projections.py')
    confirm = load('e3_confirm', 'A5_E2_run_confirmation.py')
    return SimpleNamespace(prep=prep, d=SimpleNamespace(old=old, runtime=runtime, scorer=scorer),
                           scan=scan, projection=projection, confirm=confirm)


def read_rows(path):
    rows=[]
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row=json.loads(line); need(isinstance(row,dict),'Expected JSON object'); rows.append(row)
    return rows


def validate_inputs(plan, prep_dir, h):
    prepared = plan['prepared_files']
    for name in ('inputs.jsonl','references.jsonl','smoke_ids.json','length_slice_ids.json'):
        need(sha(prep_dir/name) == prepared[name]['sha256'], 'Prepared file changed: '+name)
        need(Path(prepared[name]['path']).resolve() == (prep_dir/name).resolve(), 'Prepared file path differs')
    rows=read_rows(prep_dir/'inputs.jsonl'); refs=read_rows(prep_dir/'references.jsonl')
    need(len(rows)==len(refs)==1560,'Expected 1560 original inputs and references')
    ri={r['trace_id']:r for r in refs}; ii={r['trace_id']:r for r in rows}
    need(len(ri)==len(ii)==1560 and set(ii)==set(ri),'Duplicate/unpaired reference identities')
    need(Counter(r['split'] for r in rows)=={'test_id':360,'test_family_ood':1200},'Split sizes differ')
    originals={s:h.prep.certify_dataset(Path(plan['source_files']['data/'+s]['path']),h.d.scorer,
                   h.prep.EXPECTED_COUNTS[s],h.prep.EXPECTED_PROTOCOLS[s]) for s in h.prep.SPLITS}
    h.prep.certify_nested(originals['test_family_ood'],originals['test_length_ood'])
    for item in rows:
        tid=item['trace_id']; ref=ri[tid]; d=originals[item['split']]
        need(set(item)=={'split','trace_id','protocol_id','pair_id','messages','messages_sha256'},'Unexpected model-input field')
        need([m.get('role') for m in item['messages']]==['system','user'],'Reference answer leaked into model messages')
        need(object_hash(item['messages'])==item['messages_sha256'],'Input message hash mismatch')
        need(stable(item['messages'])==stable(d['rows'][tid]['messages'][:-1]),'Prepared messages differ from original')
        need(stable(ref['label'])==stable(d['golds'][tid]),'Prepared gold differs from original')
        need(all(ref[k]==item[k] for k in ('split','protocol_id','pair_id')),'Reference identity mismatch')
        need(item['pair_id']==d['pair_for'][tid] and item['protocol_id']==d['rows'][tid]['protocol_id'],'Pair mapping changed')
        need(h.d.scorer.typed_schema(ref['label']) and not h.d.scorer.consistency_errors(ref['label']), 'Invalid reference')
        for key,value in d['info'][tid].items(): need(stable(ref[key])==stable(value),'Derived reference metadata differs')
    smoke=h.prep.read_json(prep_dir/'smoke_ids.json')
    need(stable(smoke)==stable(h.prep.select_smoke(originals)),'Fixed smoke selection differs')
    length=h.prep.read_json(prep_dir/'length_slice_ids.json')
    need(length==sorted(originals['test_length_ood']['rows']),'Length slice differs')
    return rows,ri,smoke


def load_plan(prep_dir,h,verify_sources=True):
    env=h.prep.read_json(prep_dir/'plan.json');p=env['plan'];ph=object_hash(p)
    need(ph==env['plan_hash'],'Prepared plan hash mismatch')
    report=h.prep.read_json(prep_dir/'report.json')
    need(report.get('plan_hash')==ph and report.get('status')=='READY_FOR_RUNTIME_PREFLIGHT','Preparation incomplete')
    need(p['stage']=='E3_original_task_exploratory_backtest' and p['version']==1,'Unsupported plan')
    need(p['e2_plan_hash']==h.prep.PLAN_HASH and p['e2_config_hash']==h.prep.CONFIG_HASH,'E2 binding differs')
    need(p['models']==list(MODELS) and p['conditions']==[{'name':'clean','scale_factor':1.0},{'name':'target_off','scale_factor':0.0}], 'Model/condition plan changed')
    need(p['intervention']=={'layer_zero_based':18,'projection':'o_proj','object':'LoRA update only',
        'positions':'All input and cached generation positions','base_projection_retained':True},'Intervention plan differs')
    gen=p['native_generation']
    need(gen['max_length']==1024 and gen['max_new_tokens']==256 and gen['do_sample'] is False
        and gen['enable_thinking'] is False and gen['add_generation_prompt'] is True,'Generation plan differs')
    need(p['count']['native_outputs']==6240 and p['count']['engineering_smoke_inputs']==12,'Sample plan differs')
    e2=h.prep.read_json(p['source_files']['e2_config']['path'])
    need(e2['config_hash']==h.prep.CONFIG_HASH and object_hash(e2['configuration'])==h.prep.CONFIG_HASH,'E2 source config changed')
    need(stable(p['runtime_identity_from_E2'])==stable(e2['configuration']['runtime']),'E2 runtime mismatch')
    if verify_sources:
        for key,item in p['source_files'].items(): need(sha(item['path'])==item['sha256'],'Source drift: '+key)
    versions={n:metadata.version(n) for n in p['packages']}
    need(versions==p['packages']==p['runtime_identity_from_E2']['packages'],'Software environment drift')
    rows,refs,smoke=validate_inputs(p,prep_dir,h)
    return p,ph,rows,refs,smoke


def tokenize(tokenizer, rows, refs):
    need(tokenizer.eos_token_id is not None,'No EOS token')
    details=[]
    for i,r in enumerate(rows,1):
        prompt=tokenizer.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tokenizer(prompt)['input_ids']
        need(isinstance(ids,list) and ids and all(type(x) is int and x>=0 for x in ids),'Malformed token IDs')
        need(ids==tokenizer(prompt,add_special_tokens=False)['input_ids'],'Default/no-special tokenization differ')
        need(ids==tokenizer(prompt,truncation=True,max_length=1024)['input_ids'],'Historical tokenizer would truncate input')
        need(len(ids)<=1024,'Input over budget: '+r['trace_id'])
        # Reference is used only to check the output budget and to score, never as model input.
        answer=json.dumps(refs[r['trace_id']]['label'],ensure_ascii=False,separators=(',',':'))
        answer_ids=tokenizer(answer,add_special_tokens=False)['input_ids']
        need(len(answer_ids)+1<=256,'Reference output plus EOS exceeds 256 tokens: '+r['trace_id'])
        details.append({'trace_id':r['trace_id'],'split':r['split'],'prompt':prompt,
            'prompt_sha256':hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            'input_ids':ids,'input_ids_sha256':object_hash(ids),'prompt_tokens':len(ids),
            'reference_tokens_plus_eos':len(answer_ids)+1,'messages_sha256':r['messages_sha256']})
        if i%250==0 or i==len(rows): print(f'Tokenization {i}/{len(rows)}',flush=True)
    return details


def generate_native(model,tokenizer,item,device,torch):
    """Original evaluator generation, without diagnostic candidates/prefixes."""
    start=time.perf_counter()
    ids=torch.tensor([item['input_ids']],dtype=torch.long,device=device)
    with torch.inference_mode():
        output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=256,
            do_sample=False,use_cache=True,pad_token_id=tokenizer.eos_token_id,return_dict_in_generate=False)
    generated=output[0,ids.shape[1]:].detach().cpu().tolist()
    need(generated and all(type(x) is int and x>=0 for x in generated),'Empty/invalid generation')
    return {'trace_id':item['trace_id'],'generated_ids':generated,
        'raw_prediction':tokenizer.decode(generated,skip_special_tokens=True).strip(),
        'generated_token_count':len(generated),'hit_max_new_tokens':len(generated)>=256,
        'input_ids_sha256':item['input_ids_sha256'],'seconds':time.perf_counter()-start}


def equal_native(before,after):
    return set(before)==set(after) and all(before[t]['generated_ids']==after[t]['generated_ids']
        and before[t]['raw_prediction']==after[t]['raw_prediction']
        and before[t]['input_ids_sha256']==after[t]['input_ids_sha256'] for t in before)


@contextmanager
def effective_update_probe(entry,torch):
    """Observe first prefill output and compare it with retained base-layer output."""
    report={}
    def callback(module,args,output):
        if report: return
        need(args and args[0].ndim==3 and args[0].shape[-2]>1,'Expected prefill tensor')
        with torch.inference_mode():
            base=module.base_layer(args[0]).to(output.dtype)
            need(base.shape==output.shape,'Base/adapter output shape differs')
            delta=(output.float()-base.float())
            need(torch.isfinite(output).all().item() and torch.isfinite(delta).all().item(),'Nonfinite target output')
            report.update(base_retained=True,max_abs_adapter_effect=float(delta.abs().max().item()),
                          output_equals_base=bool(torch.equal(output,base)),
                          observed_scale=float(module.scaling[entry['adapter']]))
    handle=entry['module'].register_forward_hook(callback)
    try: yield report
    finally: handle.remove()


def condition_for(phase):
    return {'name':phase,'targets':[{'layer':18,'projection':'o_proj'}],
            'scale_factor':0.0 if phase in ('target_off','target_off_repeat') else 1.0}


def score_smoke(value,ref,original,h):
    initial=original['messages'][1]['content'].split('initial_state: ',1)[1].split('\n',1)[0]
    semantic_row={'label':ref['label'],'protocol':{'initial_state':initial}}
    return {'strict':h.d.scorer.score_one(ref['label'],value['raw_prediction']),
            'semantic':h.d.old.semantic_fields(semantic_row,value['raw_prediction'],h.d.scorer)}


def check_binding(out,h):
    env=h.prep.read_json(out/'binding.json');b=env['binding'];bh=object_hash(b)
    need(env['binding_hash']==bh,'Preflight binding changed')
    need(b['script_sha256']==sha(__file__),'Preflight implementation changed')
    need(b['helper_sha256']==HELPERS,'Helper manifest differs')
    need(sha(out/'tokenization.json')==b['tokenization_sha256'],'Bound tokenization file changed')
    for name,expected in HELPERS.items(): need(sha(HERE/name)==expected,'Helper drift: '+name)
    p,ph,rows,refs,smoke=load_plan(Path(b['prepare_dir']),h)
    need(ph==b['plan_hash'],'Prepared plan changed after binding')
    return b,bh,p,rows,refs,smoke


def gpu_worker(args,h):
    out=args.output_dir; folder=out/args.worker; folder.mkdir()
    with h.d.old.process_lock(Path(tempfile.gettempdir())/'a5_e3_cuda0_runtime_preflight.lock'), h.d.old.process_lock(out/'gpu_worker.lock'):
        b,bh,p,rows,refs,smoke=check_binding(out,h)
        runtime=deepcopy(p['runtime_identity_from_E2'])
        # Stat guard refers to the freshly content-verified files, not old E2 mtimes.
        for name,stat in b['base_stats_after_hash'].items():
            path=Path(runtime['model_path'])/name
            need(path.stat().st_size==stat['bytes'] and path.stat().st_mtime_ns==stat['mtime_ns'], 'Base changed after content hashing')
            runtime['base_weights'][name].update(stat)
        print(f'=== Runtime preflight {args.worker}: loading one model ===',flush=True)
        model,tokenizer,entries,device,torch=h.confirm.load_model(runtime,args.worker,folder,h)
        audit=h.prep.read_json(out/'tokenization.json')
        freshly=tokenize(tokenizer,rows,refs)
        need(stable(freshly)==stable(audit['inputs']),'Worker tokenization differs from CPU audit')
        byid={r['trace_id']:r for r in freshly}; originals={r['trace_id']:r for r in rows}
        selected=[byid[s['trace_id']] for s in smoke]
        target=[e for e in entries if (e['layer'],e['projection'])==(18,'o_proj')]
        need(len(target)==1,'Expected exactly one target module');target=target[0]
        initial_hook_counts=(len(target['module']._forward_pre_hooks),len(target['module']._forward_hooks))
        # Validate finally restoration under an exception before any intervention generation.
        class ExpectedInterrupt(Exception): pass
        try:
            with h.projection.scaled_projections(entries,[(18,'o_proj')],0.0,h.scan): raise ExpectedInterrupt()
        except ExpectedInterrupt: pass
        h.scan.assert_scales(entries)
        report={'status':'INCOMPLETE','binding_hash':bh,'model_id':args.worker,'phases':{},'exception_restoration_pass':True}
        phases={}
        for phase in PHASES:
            cond=condition_for(phase);results={};phase_dir=folder/phase;phase_dir.mkdir()
            probe_report={}
            instrument=phase in ('noop','target_off')
            with h.confirm.intervention(entries,cond,h):
                with (h.confirm.observed_scaling(entries,cond) if instrument else nullcontext({})) as observed:
                    for i,item in enumerate(selected,1):
                        if instrument and i==1:
                            with effective_update_probe(target,torch) as effect:
                                value=generate_native(model,tokenizer,item,device,torch)
                            probe_report=dict(effect)
                        else: value=generate_native(model,tokenizer,item,device,torch)
                        need(not value['hit_max_new_tokens'],'Engineering generation hit token limit: '+item['trace_id'])
                        scored=score_smoke(value,refs[item['trace_id']],originals[item['trace_id']],h)
                        results[item['trace_id']]=value
                        h.d.old.atomic_json(phase_dir/f'{i-1:02d}.json',{'binding_hash':bh,'model_id':args.worker,
                            'phase':phase,'result':value,'scores':scored})
                        print(f'[{args.worker}/{phase}] {i}/12 tokens={value["generated_token_count"]} seconds={value["seconds"]:.1f}',flush=True)
            h.scan.assert_scales(entries)
            need(initial_hook_counts==(len(target['module']._forward_pre_hooks),len(target['module']._forward_hooks)),
                 'Engineering observer was not removed')
            if instrument:
                need(set(observed)=={target['name']},'Observer did not identify exactly the target projection')
                calls=observed[target['name']]
                need(calls.get('full_sequence_calls',0)>=12 and calls.get('cached_single_token_calls',0)>0,'Target observer did not see prefill/cached decode')
                if cond['scale_factor']==0.0: need(probe_report.get('output_equals_base') is True,'Target-off differs from retained base projection')
                else: need(probe_report.get('max_abs_adapter_effect',0)>0,'Noop target update was not observable')
            phases[phase]=results
            report['phases'][phase]={'count':len(results),'observer':observed,'effective_update_probe':probe_report,
                                     'observational_hooks_active':instrument,'observers_removed':True}
            if phase in ('repeat','noop','restored'):
                need(equal_native(phases['clean'],results),'Clean token-level reproduction failed: '+phase)
                report['phases'][phase]['clean_reproduction']=True
            if phase=='target_off_repeat':
                need(equal_native(phases['target_off'],results),'Target-off token-level repeat failed')
                report['phases'][phase]['off_reproduction']=True
            h.d.old.atomic_json(folder/'report.json',report)
        historical={}
        for split in ('test_id','test_family_ood'):
            historical.update({x['trace_id']:x for x in read_rows(p['source_files'][args.worker+'/historical_'+split]['path'])})
        comparisons=[]
        for item in selected:
            tid=item['trace_id'];old=historical[tid];new=phases['clean'][tid]
            comparisons.append({'trace_id':tid,'split':item['split'],'raw_exact_match':old['raw_prediction']==new['raw_prediction'],
                'historical_raw':old['raw_prediction'],'fresh_raw':new['raw_prediction']})
        h.d.old.atomic_json(folder/'historical_replay.json',comparisons)
        matched=sum(x['raw_exact_match'] for x in comparisons)
        for key in ('weights','config'):
            source=p['source_files'][args.worker+'/'+key]
            need(sha(source['path'])==source['sha256'],'Adapter file changed during preflight')
        report.update(status='PASS_FOR_ENGINEERING_SCOPE' if matched==12 else 'NEEDS_HISTORICAL_DRIFT_REVIEW',
            technical_pass=True,historical_exact_match_count=matched,historical_total=12,
            all_scalings_restored=True,adapter_files_unchanged=True,
            observed_token_change_on_target_off=sum(phases['clean'][t]['generated_ids']!=phases['target_off'][t]['generated_ids'] for t in phases['clean']),
            engineering_native_outputs=72,peak_allocated_gib=torch.cuda.max_memory_allocated(0)/1024**3,
            full_backtest_started=False)
        h.d.old.atomic_json(folder/'report.json',report)
        files={str(x.relative_to(folder)):sha(x) for x in folder.rglob('*.json') if x.name!='complete.json'}
        h.d.old.atomic_json(folder/'complete.json',{'binding_hash':bh,'status':report['status'],'files_sha256':files})
        print(f'[{args.worker}] technical PASS; historical clean match {matched}/12',flush=True)


def controller(args,h):
    prep_dir=args.prepare_dir.resolve()
    need(os.name=='posix','GPU preflight must run on the Linux AutoDL host')
    print('Checking prepared plan and all source identities ...',flush=True)
    p,ph,rows,refs,smoke=load_plan(prep_dir,h)
    output_parent=prep_dir.parent
    if args.output_dir is None: out=Path(tempfile.mkdtemp(prefix='e3_original_preflight_',dir=output_parent))
    else:
        out=args.output_dir.resolve()
        need(out!=prep_dir and not out.is_relative_to(prep_dir),'Preflight output must be separate from preparation')
        out.mkdir(exist_ok=False,parents=True)
    print('Preflight output directory:',out,flush=True)
    h.d.old.atomic_json(out/'stage.json',{'stage':'E3_RUNTIME_PREFLIGHT_ONLY','plan_hash':ph,'full_backtest_started':False})
    try:
        with h.d.old.process_lock(out/'controller.lock'):
            # Common lock prevents two new preflight invocations from using the GPU concurrently.
            with h.d.old.process_lock(output_parent/'e3_runtime_preflight_gpu.lock'):
                runtime=p['runtime_identity_from_E2']; base_stats={}
                for i,(name,v) in enumerate(runtime['base_weights'].items(),1):
                    path=Path(runtime['model_path'])/name
                    print(f'Checking current base content {i}/5: {name}',flush=True)
                    before=path.stat()
                    need(sha(path)==v['sha256'],'Base content changed: '+name)
                    stat=path.stat()
                    need((before.st_size,before.st_mtime_ns)==(stat.st_size,stat.st_mtime_ns),
                         'Base file changed during hashing: '+name)
                    base_stats[name]={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
                os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
                from transformers import AutoTokenizer
                tokenizer=AutoTokenizer.from_pretrained(runtime['model_path'],local_files_only=True)
                tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
                tokenized=tokenize(tokenizer,rows,refs)
                audit={'status':'PASS','input_count':len(tokenized),'max_prompt_tokens':max(x['prompt_tokens'] for x in tokenized),
                    'max_reference_tokens_plus_eos':max(x['reference_tokens_plus_eos'] for x in tokenized),
                    'input_contains_assistant_reference':False,'inputs':tokenized}
                h.d.old.atomic_json(out/'tokenization.json',audit)
                binding={'stage':'E3_RUNTIME_PREFLIGHT_ONLY','prepare_dir':str(prep_dir),'plan_hash':ph,
                    'script_sha256':sha(__file__),'helper_sha256':HELPERS,'base_stats_after_hash':base_stats,
                    'tokenization_sha256':sha(out/'tokenization.json'),'models':list(MODELS),'phases':list(PHASES),
                    'smoke_trace_ids':[s['trace_id'] for s in smoke],'full_backtest_started':False,
                    'later_full_runner_and_analyzer_bound':False}
                bh=object_hash(binding)
                h.d.old.atomic_json(out/'binding.json',{'binding':binding,'binding_hash':bh})
                print('All 1560 native prompts validated; starting fixed 12-input GPU preflight.',flush=True)
                for model_id in MODELS:
                    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--prepare-dir',str(prep_dir),
                         '--output-dir',str(out),'--worker',model_id]
                    result=subprocess.run(cmd)
                    need(result.returncode==0,'Worker stopped: '+model_id+'; inspect error.json and log')
                reports={}
                for model_id in MODELS:
                    folder=out/model_id;done=h.prep.read_json(folder/'complete.json')
                    need(done['binding_hash']==bh,'Worker binding differs')
                    for rel,expected in done['files_sha256'].items(): need(sha(folder/rel)==expected,'Worker output changed')
                    reports[model_id]=h.prep.read_json(folder/'report.json')
                # Detect source drift over the entire session before publishing success.
                _,final_ph,_,_,_=load_plan(prep_dir,h)
                need(final_ph==ph and sha(out/'tokenization.json')==binding['tokenization_sha256'],'Preflight identity drift')
                need(sha(__file__)==binding['script_sha256'],'Preflight script changed during session')
                for name,expected in HELPERS.items():
                    need(sha(HERE/name)==expected,'Helper changed during session: '+name)
                for name,expected in base_stats.items():
                    stat=(Path(runtime['model_path'])/name).stat()
                    need((stat.st_size,stat.st_mtime_ns)==(expected['bytes'],expected['mtime_ns']),
                         'Base file changed during preflight: '+name)
                passed=all(r['status']=='PASS_FOR_ENGINEERING_SCOPE' for r in reports.values())
                summary={'stage':'E3_RUNTIME_PREFLIGHT_ONLY','status':'PREFLIGHT_PASS_FULL_RUNNER_PENDING' if passed else 'NEEDS_HISTORICAL_DRIFT_REVIEW',
                    'binding_hash':bh,'plan_hash':ph,'models':reports,'tokenization_inputs':1560,
                    'engineering_native_outputs':144,'full_backtest_outputs':0,'full_backtest_started':False,
                    'full_runner_and_analyzer_bound':False,
                    'scope':'Fixed 12-input engineering check per model; no task-level improvement claim.'}
                h.d.old.atomic_json(out/'summary.json',summary)
                lines=['=== E3 RUNTIME PREFLIGHT SUMMARY ===','status: '+summary['status'],
                    'Tokenization: 1560/1560 PASS; no prompt truncation or answer leakage',
                    'Base weight content: 5/5 PASS']
                for m,r in reports.items():
                    lines += [f'{m}: repeat/noop/off-repeat/restoration PASS; historical {r["historical_exact_match_count"]}/12',
                        f'  retained base projection / cached scaling PASS; adapter files unchanged; peak GiB={r["peak_allocated_gib"]:.3f}']
                lines += ['Engineering native outputs: 144; full backtest outputs: 0',
                          'Next: bind the full runner and analyzer; this script never launches 6240 outputs.',
                          'Saved: '+str(out/'summary.json')]
                (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
                print('\n'.join(lines),flush=True)
    except Exception as exc:
        h.d.old.atomic_json(out/'error.json',{'status':'STOPPED_BEFORE_FULL_BACKTEST','error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()})
        raise


def self_tests(h):
    # Pure Python constructed engineering fixtures; no model/tokenizer inference.
    tests=[]
    def check(name,x): need(x,name);tests.append(name)
    a={'t':{'generated_ids':[1,2],'raw_prediction':'{}','input_ids_sha256':'abc'}}
    check('exact_repeat',equal_native(a,deepcopy(a)))
    b=deepcopy(a);b['t']['generated_ids']=[1,3];check('tokens_mismatch_rejected',not equal_native(a,b))
    b=deepcopy(a);b['t']['raw_prediction']='[]';check('raw_mismatch_rejected',not equal_native(a,b))
    b=deepcopy(a);b['t']['input_ids_sha256']='other';check('input_mismatch_rejected',not equal_native(a,b))
    check('coverage_mismatch_rejected',not equal_native(a,{}))
    entries=[{'name':f'l{l}_{pr}','layer':l,'projection':pr,'adapter':'default','original_scale':2.0,
              'module':SimpleNamespace(scaling={'default':2.0})} for l in range(36) for pr in ('q_proj','k_proj','v_proj','o_proj')]
    with h.projection.scaled_projections(entries,[(18,'o_proj')],0.0,h.scan):
        check('only_target_scale_zero',sum(e['module'].scaling['default']==0 for e in entries)==1)
        check('correct_projection',next(e for e in entries if e['module'].scaling['default']==0)['name']=='l18_o_proj')
    check('all_scales_restored',all(e['module'].scaling['default']==2.0 for e in entries))
    try:
        with h.projection.scaled_projections(entries,[(18,'o_proj')],0.0,h.scan): raise RuntimeError('expected')
    except RuntimeError: pass
    check('exception_restoration',all(e['module'].scaling['default']==2.0 for e in entries))
    check('native_only_phases',len(PHASES)==6 and condition_for('noop')['scale_factor']==1.0)
    check('off_repeat_scaled',condition_for('target_off_repeat')['scale_factor']==0.0)
    print(f'E3 runtime self-tests: {len(tests)}/{len(tests)} PASS (constructed only; no GPU)',flush=True)


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--run-preflight',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--worker',choices=MODELS,help=argparse.SUPPRESS)
    args=parser.parse_args();h=helpers()
    if args.self_test: self_tests(h); return
    need(args.prepare_dir is not None,'--prepare-dir is required')
    if args.worker:
        need(args.output_dir is not None,'Worker needs bound output directory')
        try: gpu_worker(args,h)
        except Exception as exc:
            h.d.old.atomic_json(args.output_dir/(args.worker+'_error.json'),{'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()})
            raise
    else:
        need(args.run_preflight,'Use --run-preflight to run engineering; this script has no full-run mode')
        self_tests(h);controller(args,h)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        sys.exit(1)
