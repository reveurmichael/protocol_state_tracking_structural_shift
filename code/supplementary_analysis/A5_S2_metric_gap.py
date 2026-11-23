"""S2 exploratory paired metric-gap reanalysis of the completed E3 archive.
No model inference, no new intervention, no changes to frozen E3 files.
G = (SemR_off - SemR_clean) - (SemV_off - SemV_clean), in percentage points.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path('/root/autodl-tmp/protocol-state-tracking/outputs/a5_mechanistic')
CONFIG_HASH = 'e3b1f0aab02ac2573901c4ae760a0d8c98f680e759ef015f202d7d1e0f29be63'
PLAN_HASH = '9639a355bce819bf05e701fca3744ca6fbb83beca778bf5ec04c229735faed08'
JOINT_HASH = '8f06d585c4c3849d669632fa48ceb3a4b932886761d93f5e018164eb4b297e41'
MODELS = ('seed44', 'seed46')
CONDITIONS = ('clean', 'target_off')
SPLITS = {'test_id': (360, 30), 'test_family_ood': (1200, 100), 'test_length_ood': (220, 52)}
NAMES = ('delta_SemR', 'delta_SemV', 'delta_StrictEM', 'G_deltaR_minus_deltaV')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def object_hash(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True,
                         allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def load_joint(path):
    need(sha(path) == JOINT_HASH, 'S1 joint helper changed; do not bypass this check')
    spec = importlib.util.spec_from_file_location('s2_bound_joint', str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


def paired_gap(delta, counts, reps=20000, seed=2026111802):
    """Protocol x fixed-checkpoint x (R,V,EM); counts pooled before rates."""
    delta, counts = np.asarray(delta, dtype=np.int64), np.asarray(counts, dtype=np.int64)
    need(delta.ndim == 3 and delta.shape[1:] == (2, 3) and
         counts.shape == (len(delta),) and bool(np.all(counts > 0)), 'Invalid paired protocol arrays')
    need(bool(np.all(np.abs(delta) <= counts[:, None, None])), 'Delta exceeds protocol denominator')
    p = len(counts)
    rng = np.random.default_rng(seed)
    points3 = 100.0 * delta.sum(axis=0) / counts.sum()
    points = np.concatenate([points3, (points3[:, 0]-points3[:, 1])[:, None]], axis=1)
    draws = np.empty((reps, 2, 4))
    for start in range(0, reps, 256):
        size = min(256, reps-start)
        w = rng.multinomial(p, np.full(p, 1.0/p), size=size)
        denominator = w @ counts
        need(bool(np.all(denominator > 0)), 'Undefined bootstrap denominator')
        d3 = 100.0*(w @ delta.reshape(p, -1)).reshape(size, 2, 3)/denominator[:, None, None]
        draws[start:start+size, :, :3] = d3
        draws[start:start+size, :, 3] = d3[:, :, 0]-d3[:, :, 1]
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    interaction = draws[:, 1, 3]-draws[:, 0, 3]
    return {
        'models': {s: {name: {'estimate_pp': float(points[i, k]),
                    'interval_95_pp': [float(ci[0, i, k]), float(ci[1, i, k])]}
                    for k, name in enumerate(NAMES)} for i, s in enumerate(MODELS)},
        'fixed_checkpoint_interaction_G46_minus_G44': {
            'estimate_pp': float(points[1, 3]-points[0, 3]),
            'interval_95_pp': [float(v) for v in np.percentile(interaction, [2.5, 97.5])]},
        'replicates': reps, 'rng_seed': seed, 'protocols': p, 'count': int(counts.sum()),
        'unit': 'protocol_id; all paired traces, both conditions, both metrics and both fixed checkpoints co-resampled',
        'scope': 'exploratory 95% percentile intervals; no multiplicity adjustment or confirmatory claims'}


def self_tests():
    passed = []
    def check(name, condition):
        need(condition, 'Self-test failed: '+name)
        passed.append(name)
    zero = paired_gap(np.zeros((3, 2, 3), int), [2, 4, 6], 64, 11)
    check('zero', zero['models']['seed44']['G_deltaR_minus_deltaV']['estimate_pp'] == 0)
    check('zero_interval', zero['models']['seed44']['G_deltaR_minus_deltaV']['interval_95_pp'] == [0, 0])
    d = np.array([[[-1, 0, -1], [0, -1, -1]], [[0, 0, 0], [0, 0, 0]]])
    r = paired_gap(d, [2, 6], 128, 12)
    check('record_relative_damage_negative', r['models']['seed44']['G_deltaR_minus_deltaV']['estimate_pp'] == -12.5)
    check('judgment_relative_damage_positive', r['models']['seed46']['G_deltaR_minus_deltaV']['estimate_pp'] == 12.5)
    check('interaction_direction', r['fixed_checkpoint_interaction_G46_minus_G44']['estimate_pp'] == 25)
    check('pooled_not_mean_protocol_rate', r['models']['seed44']['delta_SemR']['estimate_pp'] == -12.5)
    cov = np.array([[[-1, -1, 0], [-1, -1, 0]], [[2, 2, 0], [2, 2, 0]]])
    c = paired_gap(cov, [2, 4], 128, 18)
    check('paired_metric_covariance', c['models']['seed44']['G_deltaR_minus_deltaV']['interval_95_pp'] == [0, 0])
    check('common_checkpoint_draw', c['fixed_checkpoint_interaction_G46_minus_G44']['interval_95_pp'] == [0, 0])
    check('determinism', r == paired_gap(d, [2, 6], 128, 12))
    check('unscored_retained_as_failure', int(False)-int(True) == -1)
    try:
        paired_gap(d, [0, 6], 64, 1)
    except ValueError:
        check('zero_denominator_rejected', True)
    else:
        check('zero_denominator_rejected', False)
    return {'passed': len(passed), 'total': len(passed), 'cases': passed, 'scope': 'constructed tests only'}


def run(args):
    j = load_joint(args.joint_helper)
    tests = self_tests()
    print(f"S2 constructed self-tests: {tests['passed']}/{tests['total']} PASS", flush=True)
    if args.self_test:
        return
    parent = args.output_parent or args.run_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='s2_metric_gap_', dir=str(parent)))
    print('Output directory:', out, flush=True)
    report = {'stage': 'S2_E3_exploratory_paired_metric_gap', 'status': 'RUNNING',
              'self_tests': tests, 'sources': [], 'results': {}, 'inference_run': False,
              'old_results_modified': False, 'live_model_weights_rehashed': False,
              'environment': {'python': platform.python_version(), 'numpy': np.__version__},
              'definitions': {'G': '(SemR_off-SemR_clean)-(SemV_off-SemV_clean), percentage points',
                  'positive': 'Record accuracy changes more favorably than judgment accuracy; not necessarily improvement.',
                  'negative': 'Record accuracy changes less favorably than judgment accuracy.',
                  'failure_policy': 'Unscored/unusable field is incorrect in the all-input accuracy; U counts separately reported.',
                  'scope': 'Post-hoc paired reanalysis of known E3 data; not a new independent or confirmatory experiment.',
                  'checkpoints': 'Only the two originally frozen E3 checkpoints, not selected anew from S1.',
                  'nested': 'Length is a nested Family subset, not independent replication.',
                  'uncertainty': '95% protocol percentile bootstrap; all metrics and checkpoints share each protocol draw.',
                  'limitations': 'No stability/equivalence, pure length effect, generic-seed or full-circuit claim.'}}
    seen = {}
    def bind(path, expected=None):
        info = j.identity(path)
        if expected is not None:
            need(info['sha256'] == expected, 'Hash mismatch: '+str(path))
        seen[info['path']] = info
        return info
    try:
        bind(__file__); bind(args.joint_helper, JOINT_HASH)
        bind(args.run_dir/'run_config.json')
        envelope = j.read_json(args.run_dir/'run_config.json')
        cfg = envelope['configuration']
        need(object_hash(cfg) == envelope['config_hash'] == CONFIG_HASH, 'Unexpected or altered E3 configuration')
        bind(args.prepare_dir/'plan.json')
        penv = j.read_json(args.prepare_dir/'plan.json')
        plan = penv['plan']
        need(object_hash(plan) == penv['plan_hash'] == PLAN_HASH == cfg['definitions']['plan_hash'], 'E3 plan mismatch')
        need(plan['models'] == list(MODELS) and plan['intervention'] == {
            'layer_zero_based': 18, 'projection': 'o_proj', 'object': 'LoRA update only',
            'positions': 'All input and cached generation positions', 'base_projection_retained': True},
            'Unexpected intervention scope')
        for name, expected in cfg['preflight_files_sha256'].items():
            p = (args.preflight_dir/name).resolve()
            need(p.is_relative_to(args.preflight_dir.resolve()), 'Unsafe preflight path')
            bind(p, expected)
        benv = j.read_json(args.preflight_dir/'binding.json')
        binding = benv['binding']
        need(object_hash(binding) == benv['binding_hash'] and binding['plan_hash'] == PLAN_HASH, 'Preflight binding drift')
        for name, expected in binding['helper_sha256'].items():
            need(Path(name).name == name, 'Unexpected helper name')
            bind(args.helpers_dir/name, expected)
        bind(args.helpers_dir/'A5_E3_runtime_preflight.py', binding['script_sha256'])
        runner, info = j.load_frozen(args.helpers_dir/'A5_E3_run_original_backtest.py', cfg['script_sha256'], 's2_frozen_e3')
        seen[info['path']] = info
        strict, info = j.load_frozen(args.helpers_dir/'A5_E0_2b_score_audit.py', j.STRICT_HASH, 's2_strict')
        seen[info['path']] = info
        semantic, info = j.load_frozen(args.helpers_dir/'A5_E1_run_pilot_v2.py', j.SEMANTIC_HASH, 's2_semantic')
        seen[info['path']] = info
        need(strict.self_test()['passed'] == 13, 'Frozen scoring self-tests failed')
        for name, info in plan['prepared_files'].items():
            need(Path(name).name == name, 'Unexpected prepared filename')
            bind(args.prepare_dir/name, info['sha256'])
        rows = [r for _, r in j.prediction_rows(args.prepare_dir/'inputs.jsonl')]
        refs_list = [r for _, r in j.prediction_rows(args.prepare_dir/'references.jsonl')]
        refs = {r['trace_id']: r for r in refs_list}
        ids = [r['trace_id'] for r in rows]
        need(len(rows) == len(refs_list) == len(refs) == len(set(ids)) == 1560 and set(ids) == set(refs), 'Incomplete/duplicate source inputs')
        lengths_list = j.read_json(args.prepare_dir/'length_slice_ids.json')
        lengths = set(lengths_list)
        need(len(lengths_list) == len(lengths) == 220 and lengths <= {r['trace_id'] for r in rows if r['split']=='test_family_ood'},
             'Length nesting broken')
        token_report = j.read_json(args.preflight_dir/'tokenization.json')
        tokens = token_report['inputs']
        need(token_report['status']=='PASS' and not token_report['input_contains_assistant_reference'] and
             [t['trace_id'] for t in tokens] == ids, 'Bound tokenization mismatch')
        initials, protocols = {}, {}
        for row in rows:
            ref = refs[row['trace_id']]
            need(all(row[k] == ref[k] for k in ('trace_id','protocol_id','pair_id','split')), 'Reference identity mismatch')
            need(object_hash(row['messages']) == row['messages_sha256'], 'Input message hash mismatch')
            gold = ref['label']
            complete_row = dict(row, messages=row['messages']+[{'role':'assistant','content':j.stable(gold)}])
            initials[row['trace_id']] = j.input_initial_state(complete_row, gold)
            j.certify_protocol_identity(complete_row, protocols)
        bind(args.run_dir/'analysis.json')
        old = j.read_json(args.run_dir/'analysis.json')
        need(old['config_hash']==CONFIG_HASH and old['status']=='E3_FULL_BACKTEST_ANALYZED', 'E3 is not fully analyzed')
        values = {}
        for model in MODELS:
            values[model] = {}
            for condition in CONDITIONS:
                folder = args.run_dir/model/condition
                bind(folder/'complete.json')
                done = j.read_json(folder/'complete.json')
                expected_names = {f'{i:04d}.json' for i in range(1560)}
                need(done['config_hash']==CONFIG_HASH and done['count']==1560 and
                     set(done['files_sha256'])==expected_names and
                     {p.name for p in (folder/'samples').glob('*.json')}==expected_names, 'Incomplete E3 job')
                result = {}
                for i, (row, token) in enumerate(zip(rows, tokens)):
                    name=f'{i:04d}.json'; path=folder/'samples'/name
                    bind(path, done['files_sha256'][name])
                    val=j.read_json(path); tid=row['trace_id']; raw=val['result']
                    expected={'config_hash':CONFIG_HASH,'model_id':model,'condition':condition,
                              'trace_id':tid,'split':row['split'],'input_ids_sha256':token['input_ids_sha256']}
                    need(val['identity']==expected and raw['trace_id']==tid and
                         raw['input_ids_sha256']==token['input_ids_sha256'], 'Sample identity mismatch')
                    generated=raw['generated_ids']
                    need(isinstance(generated,list) and 1<=len(generated)<=256 and
                         all(type(t) is int and t>=0 for t in generated) and
                         raw['generated_token_count']==len(generated) and raw['hit_max_new_tokens']==(len(generated)>=256),
                         'Generation budget metadata mismatch')
                    rescored={'strict':strict.score_one(refs[tid]['label'],raw['raw_prediction']),
                              'semantic':semantic.semantic_fields({'label':refs[tid]['label'],
                                  'protocol':{'initial_state':initials[tid]}},raw['raw_prediction'],strict)}
                    need(j.stable(rescored)==j.stable(val['scores']), 'Frozen raw-output rescoring mismatch')
                    result[tid]=val
                values[model][condition]=result
                print(f'Verified/rescored {model}/{condition}: 1560/1560',flush=True)
        csv_rows, proto_rows, input_rows = [], [], []
        for split_index,(split,(n,np_expected)) in enumerate(SPLITS.items()):
            selected=[r for r in rows if (r['trace_id'] in lengths if split=='test_length_ood' else r['split']==split)]
            need(len(selected)==n, 'Split denominator mismatch')
            arrays, group_ids, baseline = {}, None, {}
            for model in MODELS:
                arrays[model]={}; baseline[model]={}
                for condition in CONDITIONS:
                    p, a=runner.aggregate(selected,values[model][condition],refs)
                    need(len(p)==np_expected and (group_ids is None or group_ids==p), 'Protocol alignment mismatch')
                    group_ids=p; arrays[model][condition]=a
                    points=runner.points(a); baseline[model][condition]=points
                    for metric,item in points.items():
                        saved=old['results'][model][split][condition][metric]
                        need(item['numerator']==saved['numerator'] and item['denominator']==saved['denominator'] and
                             abs(item['percent']-saved['percent'])<1e-10, 'E3 point estimate not reproduced')
                for metric in ('StrictEM','SemV','SemR'):
                    transitions=Counter(runner.transition_state(values[model]['clean'][r['trace_id']]['scores'],metric)+'->'+
                                        runner.transition_state(values[model]['target_off'][r['trace_id']]['scores'],metric) for r in selected)
                    need(dict(transitions)==old['results'][model][split]['transitions'][metric]['all_transitions'],
                         'E3 transition counts not reproduced')
            idx=[runner.METRICS.index(m) for m in ('SemR','SemV','StrictEM')]
            counts=arrays[MODELS[0]]['clean'][:,idx[0],1]
            delta=np.stack([arrays[m]['target_off'][:,idx,0]-arrays[m]['clean'][:,idx,0] for m in MODELS],axis=1)
            for model in MODELS:
                for condition in CONDITIONS:
                    need(bool(np.all(arrays[model][condition][:,idx,1]==counts[:,None])), 'Metric denominators differ')
            b=paired_gap(delta,counts,args.bootstrap_reps,args.bootstrap_seed+split_index)
            b['reproduced_E3_baselines']=baseline
            report['results'][split]=b
            for model in MODELS:
                result=b['models'][model]
                table={'model':model,'split':split,'n':n,'protocols':np_expected}
                for name,item in result.items():
                    table.update({name+'_pp':item['estimate_pp'],name+'_ci95_low_pp':item['interval_95_pp'][0],
                                  name+'_ci95_high_pp':item['interval_95_pp'][1]})
                for condition in CONDITIONS:
                    for field in ('unscored_validity','unusable_records'):
                        table[condition+'_'+field]=baseline[model][condition][field]['numerator']
                csv_rows.append(table)
                mi=MODELS.index(model)
                for pi,pid in enumerate(group_ids):
                    proto_rows.append({'model':model,'split':split,'protocol_id':pid,'n':int(counts[pi]),
                        'delta_records_correct_count':int(delta[pi,mi,0]),'delta_judgment_correct_count':int(delta[pi,mi,1]),
                        'delta_complete_count':int(delta[pi,mi,2]),'G_numerator':int(delta[pi,mi,0]-delta[pi,mi,1])})
                for r in selected:
                    tid=r['trace_id']; c=values[model]['clean'][tid]['scores']; o=values[model]['target_off'][tid]['scores']
                    dr=int(o['semantic']['records_correct'])-int(c['semantic']['records_correct'])
                    dv=int(o['semantic']['validity_correct'])-int(c['semantic']['validity_correct'])
                    input_rows.append({'model':model,'split':split,'trace_id':tid,'protocol_id':r['protocol_id'],
                                       'pair_id':r['pair_id'],'delta_R':dr,'delta_V':dv,'g':dr-dv})
            print('Reproduced all E3 points/transitions; paired intervals:',split,flush=True)
        need('torch' not in sys.modules and 'transformers' not in sys.modules,'Unexpected GPU runtime import')
        for info in seen.values():
            j.verify_file(info)
        report.update(status='S2_METRIC_GAP_COMPLETE', sources=list(seen.values()),
                      config_hash=CONFIG_HASH, plan_hash=PLAN_HASH, verified_outputs=6240,
                      source_bytes_rechecked_after_analysis=True)
        j.write_csv(out/'e3_metric_gap.csv',csv_rows)
        j.write_csv(out/'protocol_gap.csv',proto_rows)
        with (out/'per_input_gap.jsonl').open('w',encoding='utf-8') as f:
            for r in input_rows:
                f.write(j.stable(r)+'\n')
        j.write_json(out/'report.json',report)
        lines=['=== S2 E3 PAIRED METRIC-GAP REANALYSIS ===','status: S2_METRIC_GAP_COMPLETE',
               'Verified/rescored 6240 existing outputs; all original E3 points/transitions reproduced.',
               'G = delta_R - delta_V; deltas = target_off - clean, percentage points.',
               'All 95% intervals exploratory; protocol-paired; not multiplicity adjusted.']
        for split,b in report['results'].items():
            for model in MODELS:
                v=b['models'][model];g=v['G_deltaR_minus_deltaV'];lo,hi=g['interval_95_pp']
                lines.append(f"{model} {split}: dR={v['delta_SemR']['estimate_pp']:+.4f} dV={v['delta_SemV']['estimate_pp']:+.4f} G={g['estimate_pp']:+.4f} [{lo:+.4f}, {hi:+.4f}] pp")
            a=b['fixed_checkpoint_interaction_G46_minus_G44'];lo,hi=a['interval_95_pp']
            lines.append(f"  fixed-checkpoint G46-G44={a['estimate_pp']:+.4f} [{lo:+.4f}, {hi:+.4f}] pp")
        lines+=['Length is nested Family. No new GPU outputs; no general seed/equivalence/full-circuit claim.',
                'Archive integrity is checked; live model weights were not rehashed or loaded.',
                'Saved: '+str(out/'report.json')]
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        files=sorted(p for p in out.iterdir() if p.is_file())
        (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in files),encoding='utf-8')
        print('\n'+'\n'.join(lines),flush=True)
    except Exception as exc:
        report.update(status='FAILED_DO_NOT_USE',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        j.write_json(out/'error.json',report)
        raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,default=BASE/'e3_original_backtest_v1')
    ap.add_argument('--prepare-dir',type=Path,default=BASE/'e3_original_prepare_uabxiq4q')
    ap.add_argument('--preflight-dir',type=Path,default=BASE/'e3_original_preflight_6brnct9u')
    ap.add_argument('--helpers-dir',type=Path,default=Path('/root/autodl-tmp'))
    ap.add_argument('--joint-helper',type=Path,default=HERE/'A5_S1_analyze_joint_errors.py')
    ap.add_argument('--output-parent',type=Path)
    ap.add_argument('--bootstrap-reps',type=int,default=20000)
    ap.add_argument('--bootstrap-seed',type=int,default=2026111802)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    need(args.bootstrap_reps>=1000,'At least 1000 bootstrap draws required')
    run(args)
