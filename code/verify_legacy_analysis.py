"""Run portable legacy CPU checks without rewriting historical source hashes."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
from prepare_legacy_helpers import ROOT,prepare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='Also check S1 archived examples and reproduce all S2 outputs/intervals')
    p.add_argument('--extracted-dir',type=Path,default=ROOT/'.audit/e3/extracted_archive',
                   help='E3 extraction from the documented E3 verifier; required with --full')
    p.add_argument('--output-dir',type=Path,default=ROOT/'.audit/legacy')
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    helpers,provenance=prepare(out/'helpers')
    commands=[]
    def run(script,arguments,name):
        cmd=[sys.executable,str(ROOT/script),*map(str,arguments)]
        result=subprocess.run(cmd,cwd=ROOT,text=True,encoding='utf-8',errors='replace',capture_output=True)
        (out/(name+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        commands.append({'check':name,'exit_code':result.returncode,'log':name+'.log'})
        if result.returncode:
            print(result.stdout+result.stderr,file=sys.stderr)
            raise RuntimeError(name+' failed; see '+str(out/(name+'.log')))
        print(name+': PASS',flush=True)
    run('code/n2_n3/A5_N3_analyze_id_sensitivity.py',['--helper-dir',helpers,'--self-test'],'n3_self_test')
    s2base=['--helpers-dir',helpers,'--joint-helper',helpers/'A5_S1_analyze_joint_errors.py']
    run('code/supplementary_analysis/A5_S2_metric_gap.py',s2base+['--self-test'],'s2_self_test')
    verified={}
    if args.full:
        e3=args.extracted_dir.resolve()
        if not (e3/'e3_original_backtest_v1/run_config.json').is_file():
            raise FileNotFoundError('First run: python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir .audit/e3')
        run('code/supplementary_analysis/A5_S1_validate_joint_v1.py',['--source-dir',e3,'--helpers-dir',helpers],'s1_archived_and_synthetic')
        before=set(out.glob('s2_metric_gap_*'))
        run('code/supplementary_analysis/A5_S2_metric_gap.py',s2base+[
            '--run-dir',e3/'e3_original_backtest_v1',
            '--prepare-dir',e3/'e3_original_prepare_uabxiq4q',
            '--preflight-dir',e3/'e3_original_preflight_6brnct9u',
            '--output-parent',out],'s2_numerical_reproduction')
        created=set(out.glob('s2_metric_gap_*'))-before
        if len(created)!=1:raise ValueError('Expected one fresh S2 result directory')
        result_dir=created.pop();stored=ROOT/'data/s2_metric_gap'
        result=json.loads((result_dir/'report.json').read_text(encoding='utf-8'))
        original=json.loads((stored/'report.json').read_text(encoding='utf-8'))
        if result['status']!='S2_METRIC_GAP_COMPLETE' or result['results']!=original['results']:
            raise ValueError('S2 numerical results differ from distributed report')
        for name in ['e3_metric_gap.csv','protocol_gap.csv','per_input_gap.jsonl']:
            if (result_dir/name).read_bytes()!=(stored/name).read_bytes():
                raise ValueError('S2 numerical file differs: '+name)
        verified={'s2_saved_outputs_rescored':6240,'s2_report_results_equal':True,
                  's2_numerical_files_byte_identical':['e3_metric_gap.csv','protocol_gap.csv','per_input_gap.jsonl'],
                  's1_actual_archived_model_split_checks':6,'s1_synthetic_pipeline_checks':1}
    report={'status':'PASS','helpers':len(provenance),'commands':commands,'numerical_verification':verified,
            'scope':'N3 constructed tests only; S1 two archived checkpoints plus explicitly synthetic pipeline checks; S2 saved-output numerical reproduction with --full. No model generation or GPU work.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Legacy analysis checks passed. Report: '+str(out/'verification.json'))

if __name__=='__main__':main()
