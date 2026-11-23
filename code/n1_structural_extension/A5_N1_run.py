"""Bound N1 five-condition execution. Bind CPU code first, then engineering only.
--run requires both checkpoints' engineering receipts and never changes the plan.
"""
from __future__ import annotations
import argparse
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import A5_N1_execution_common as C

HERE=Path(__file__).resolve().parent

def tests(h):
    import A5_N1_analyze as A
    import A5_N1_runtime as R
    result={'common':C.self_tests(),'frozen_design':h['freeze'].self_tests(),
            'scorer':h['strict'].self_test(),'analyzer':A.self_tests(h),'runtime':R.self_tests()}
    print('N1 CPU binding/scoring/statistics/runtime-mock self-tests: PASS',flush=True)
    return result

def bind(args):
    C.need(args.plan_dir is not None,'--plan-dir is required for binding')
    h=C.helpers(args.helper_dir); checks=tests(h); ctx=C.load_plan(args.plan_dir,h,True)
    out=args.output_dir.resolve(); pd=args.plan_dir.resolve()
    C.need(out!=pd and not out.is_relative_to(pd) and not pd.is_relative_to(out),'Execution output must be separate from frozen data')
    cfg={'stage':'N1_FROZEN_EXECUTION','version':1,'plan_hash':C.PLAN_HASH,'plan_dir':str(pd),
         'helper_dir':str(Path(args.helper_dir or HERE).resolve()),'implementation_files':C.implementation_files(args.helper_dir),
         'engineering_sources':ctx['engineering_sources'],'engineering_trace_ids':[r['trace_id'] for r in ctx['smoke_inputs']],
         'engineering_policy':'12 fixed original E3 inputs, all five conditions with repeat/noop/restore; disjoint from formal N1',
         'models':C.MODELS,'conditions':C.CONDITIONS,'formal_output_count':7680,
         'formal_inference_allowed_only_after_both_engineering_receipts':True,
         'analysis_implementation':'All-input raw re-scoring; primary and secondary protocol-stratified paired intervals',
         'numpy_version':metadata.version('numpy'),'python_major_minor':list(sys.version_info[:2])}
    envelope={'config_hash':C.digest(cfg),'configuration':cfg}
    if out.exists():
        C.need((out/'run_config.json').is_file(),'Existing output directory lacks matching config; use a fresh output path')
        C.need(C.read(out/'run_config.json')==envelope,'Existing bound implementation/config differs; do not overwrite it')
    else:
        out.mkdir(parents=True); C.atomic_json(out/'run_config.json',envelope)
    C.atomic_json(out/'binding_tests.json',{'config_hash':envelope['config_hash'],'tests':checks,'model_loaded':False})
    print('N1_RUNNER_AND_ANALYZER_BOUND\nconfig_hash: '+envelope['config_hash'],flush=True)
    print('7680 formal outputs planned; GPU inference NOT RUN.\nSaved: '+str(out/'run_config.json'),flush=True)

def validate_launch(ctx,path,phase):
    launch=C.read(path); C.need(launch['config_hash']==ctx['config_hash'] and launch['phase']==phase,'Launch identity mismatch')
    C.need(C.digest(launch['payload'])==launch['launch_hash'],'Launch guard hash mismatch')
    C.need(launch['payload']['config_hash']==ctx['config_hash'] and launch['payload']['phase']==phase,'Launch payload mismatch')
    stats=launch['payload']['base_stats_after_hash']; C.check_base_stats(ctx,stats); ctx['base_stats_after_hash']=stats
    return launch

def worker(args):
    import A5_N1_runtime as R
    ctx=C.load_context(args.output_dir,False)
    C.need(os.name=='posix' and args.launch_file is not None,'GPU workers require explicit Linux controller launch')
    validate_launch(ctx,args.launch_file,args.phase)
    if args.phase=='formal': C.check_engineering(ctx)
    try:
        # Shared worker lock survives the controller, preventing orphan overlap.
        with ctx['helpers']['old'].process_lock(ctx['out'].parent/'n1_gpu_worker.lock'):
            if args.phase=='engineering': R.engineering(ctx,args.worker)
            else: R.generate_model(ctx,args.worker)
        C.check_base_stats(ctx,ctx['base_stats_after_hash'])
    except Exception as exc:
        C.atomic_json(ctx['out']/(args.phase+'_'+args.worker+'_error.json'),
                      {'config_hash':ctx['config_hash'],'error':str(exc),'traceback':traceback.format_exc(),'formal_results_preserved':True})
        raise

def run_phase(args,phase):
    ctx=C.load_context(args.output_dir,True); out=ctx['out']
    C.need(os.name=='posix','GPU execution belongs on the Linux AutoDL host')
    C.need(metadata.version('numpy')==ctx['config']['numpy_version'],'NumPy changed since analysis binding')
    C.need(list(sys.version_info[:2])==ctx['config']['python_major_minor'],'Python changed since binding')
    if phase=='formal': C.check_engineering(ctx)
    if phase=='engineering':
        C.need(not any((out/'results').rglob('*.json')),'Formal outputs already exist; do not rerun/overwrite preflight status. Use --run to resume.')
    old=ctx['helpers']['old']
    with old.process_lock(out/'controller.lock'),old.process_lock(out.parent/'n1_gpu_controller.lock'):
        # Check an orphan worker before touching launch files or engineering output.
        with old.process_lock(out.parent/'n1_gpu_worker.lock'): pass
        stats=C.verify_base(ctx); ctx['base_stats_after_hash']=stats
        payload={'config_hash':ctx['config_hash'],'phase':phase,'base_stats_after_hash':stats,'started_unix':time.time()}
        launch={'config_hash':ctx['config_hash'],'phase':phase,'payload':payload,'launch_hash':C.digest(payload)}
        path=out/('launch_'+phase+'.json'); C.atomic_json(path,launch)
        for model in C.MODELS:
            cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--output-dir',str(out),
                 '--worker',model,'--phase',phase,'--launch-file',str(path)]
            print('\n=== '+phase+' '+model+' ===',flush=True)
            done=subprocess.run(cmd)
            C.need(done.returncode==0,'Worker stopped: '+model+'; preserve files and inspect its error/log')
        C.check_base_stats(ctx,stats)
        final=C.load_context(out,True); C.need(final['config_hash']==ctx['config_hash'],'Implementation changed during run')
        reports=C.check_engineering(ctx)
        if phase=='engineering':
            s={'status':'N1_PREFLIGHT_PASS','config_hash':ctx['config_hash'],'plan_hash':C.PLAN_HASH,
               'engineering_native_outputs':360,'formal_native_outputs':0,'models':reports,'base_content_hashed':5,
               'full_run_started':False,'scope':'Engineering validation only; no N1 task results'}
            C.atomic_json(out/'preflight_summary.json',s)
            lines=['=== N1 FIVE-CONDITION RUNTIME PREFLIGHT ===','status: N1_PREFLIGHT_PASS',
                   'Two checkpoints: clean/repeat/noop, target and all three controls off-repeat/restoration PASS.',
                   'N1 token hashes: 768/768 per checkpoint checked; no reference answer in prompts.',
                   'Base shards rehashed: 5/5; LoRA-only effective change and cached scaling checked.',
                   'Engineering outputs: 360; formal N1 outputs: 0.',
                   'Saved: '+str(out/'preflight_summary.json')]
            (out/'preflight_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('\n'.join(lines),flush=True)
        else: analyze(ctx)

def analyze(ctx):
    import A5_N1_analyze as A
    C.need(metadata.version('numpy')==ctx['config']['numpy_version'],'NumPy changed since statistical implementation binding')
    C.check_engineering(ctx); result_map=C.completed_results(ctx)
    A.analyze(ctx,result_map)
    # Detect concurrent source/result changes before declaring final completion.
    C.load_context(ctx['out'],True); C.completed_results(ctx)
    files={p.name:C.sha(p) for p in ctx['out'].iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.txt') and p.name!='analysis_complete.json'}
    C.atomic_json(ctx['out']/'analysis_complete.json',{'status':'N1_FULL_CONFIRMATION_ANALYZED','plan_hash':C.PLAN_HASH,
                  'config_hash':ctx['config_hash'],'native_outputs':7680,'files_sha256':files})
    print('N1_FULL_CONFIRMATION_ANALYZED\nSaved: '+str(ctx['out']/'analysis.json'),flush=True)

def main():
    sys.dont_write_bytecode=True
    ap=argparse.ArgumentParser(description=__doc__); mode=ap.add_mutually_exclusive_group()
    for m in ('bind','preflight','run','analyze','self-test'): mode.add_argument('--'+m,action='store_true')
    ap.add_argument('--plan-dir',type=Path); ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--helper-dir',type=Path,help='Frozen legacy helpers directory; defaults to script folder')
    ap.add_argument('--worker',choices=C.MODELS,help=argparse.SUPPRESS)
    ap.add_argument('--phase',choices=('engineering','formal'),help=argparse.SUPPRESS)
    ap.add_argument('--launch-file',type=Path,help=argparse.SUPPRESS)
    a=ap.parse_args()
    if a.self_test: tests(C.helpers(a.helper_dir)); return
    C.need(a.output_dir is not None,'--output-dir is required')
    if a.worker: C.need(a.phase is not None,'Worker phase missing'); worker(a)
    elif a.bind: bind(a)
    elif a.preflight: run_phase(a,'engineering')
    elif a.run: run_phase(a,'formal')
    elif a.analyze:
        ctx=C.load_context(a.output_dir,True)
        with ctx['helpers']['old'].process_lock(ctx['out']/'controller.lock'),ctx['helpers']['old'].process_lock(ctx['out'].parent/'n1_gpu_worker.lock'):
            analyze(ctx)
    else: ap.error('Choose --bind, --preflight, --run, --analyze or --self-test')

if __name__=='__main__': main()
