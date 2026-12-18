"""Local QA only: archived actual runs plus clearly synthetic pipeline fixtures."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-dir', type=Path, default=ROOT / '.audit/e3/extracted_archive',
                    help='Verified E3 extraction produced by code/e3_backtest/verify.py')
parser.add_argument('--helpers-dir', type=Path, default=ROOT / '.audit/legacy/helpers',
                    help='Frozen helpers prepared by code/prepare_legacy_helpers.py')
parser.add_argument('--data-dir', type=Path,
                    default=ROOT / 'data/benchmark/protocol_state_tracking_v1/chat/compact_delta')
options = parser.parse_args()
SOURCE = options.source_dir.resolve()
DATA = options.data_dir.resolve()
SCRIPT = options.helpers_dir.resolve() / 'A5_S1_analyze_joint_errors.py'
spec = importlib.util.spec_from_file_location('joint', SCRIPT)
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
scorer, strict_info = joint.load_frozen(options.helpers_dir / 'A5_E0_2b_score_audit.py', joint.STRICT_HASH, 'strict_qa')
sem, sem_info = joint.load_frozen(options.helpers_dir / 'A5_E1_run_pilot_v2.py', joint.SEMANTIC_HASH, 'sem_qa')
expected = {
    ('44', 'test_id'): (360, 360, 360, 0, 0, 0),
    ('44', 'test_family_ood'): (952, 1010, 1071, 116, 190, 0),
    ('44', 'test_length_ood'): (141, 166, 172, 28, 54, 0),
    ('46', 'test_id'): (360, 360, 360, 0, 0, 0),
    ('46', 'test_family_ood'): (779, 979, 790, 9, 209, 12),
    ('46', 'test_length_ood'): (153, 218, 155, 0, 0, 2),
}
ref = {sp: scorer.load_reference(DATA / (sp+'.jsonl')) for sp in joint.SPLITS}
for (seed, split), want in expected.items():
    rows, golds, pairs = ref[split]
    pair_ids = {t: p for p, tt in pairs.items() for t in tt}
    pred = {r['trace_id']: r for _, r in scorer.jsonl(SOURCE / 'e3_original_prepare_uabxiq4q' /
                                                  f'seed{seed}_{split}_historical_audit.jsonl')}
    assert set(pred) == set(rows)
    scores = []
    for tid, row in rows.items():
        initial = joint.input_initial_state(row, golds[tid])
        scores.append(joint.score_trace(seed, split, row, golds[tid], pair_ids[tid],
                                       pred[tid]['raw_prediction'], initial, scorer, sem))
    a = joint.summarize(scores, 'semantic')
    m = a['metrics']
    got = tuple(m[k]['numerator'] for k in ('StrictEM', 'validity', 'records',
                                          'records_correct_judgment_wrong', 'FR', 'FA'))
    assert got == want, (seed, split, got, want)
    assert sum(a['matrix'].values()) == len(rows)
    print('ACTUAL ARCHIVED CHECK', seed, split, 'PASS', got, flush=True)

# Full pipeline contract test. The responses below are SYNTHETIC, NOT new model results.
# Everything is written inside an automatically removed temporary directory.
with tempfile.TemporaryDirectory(prefix='s1_SYNTHETIC_PIPELINE_QA_') as tmp:
    root = Path(tmp)
    inventory = {'stage': 'S1_inventory_only', 'status': 'FILES_AND_REFERENCE_COVERAGE_PASS',
                 'prediction_files_passed': 15, 'issues': [], 'root': str(root),
                 'script': joint.identity(SCRIPT), 'frozen_reference_reader': strict_info,
                 'reference_length_nesting': {'status': 'PASS'}, 'references': {}, 'models': {}}
    for sp in joint.SPLITS:
        inventory['references'][sp] = dict(joint.identity(DATA / (sp+'.jsonl')), status='PASS')
    for seed in joint.SEEDS:
        folder = root / ('seed'+seed)
        folder.mkdir()
        synthetic_source = folder / 'SYNTHETIC_NOT_MODEL.bin'
        synthetic_source.write_bytes(b'SYNTHETIC FIXTURE ONLY')
        model = {k: joint.identity(synthetic_source) for k in ('adapter_weight', 'adapter_config', 'run')}
        model.update(predictions={}, length_prediction_nesting={'status': 'PASS'})
        for sp in joint.SPLITS:
            rows, golds, _ = ref[sp]
            f = folder / (sp+'_predictions.jsonl')
            with f.open('w', encoding='utf-8') as handle:
                for tid, row in rows.items():
                    # Gold serialization used ONLY as a synthetic perfect-answer fixture.
                    raw = joint.stable(golds[tid])
                    if seed == '43':
                        raw = 'not JSON'
                    elif seed == '44':
                        raw = joint.stable(dict(golds[tid], is_valid=not golds[tid]['is_valid']))
                    elif seed == '45':
                        raw = joint.stable({'valid': golds[tid]['is_valid'], 'state_changes': golds[tid]['state_changes']})
                    handle.write(joint.stable({'trace_id': tid, 'protocol_id': row['protocol_id'],
                                               'label': golds[tid], 'raw_prediction': raw})+'\n')
            model['predictions'][sp] = dict(joint.identity(f), status='PASS')
        inventory['models'][seed] = model
    inv = root / 'SYNTHETIC_inventory.json'
    joint.write_json(inv, inventory)
    args = argparse.Namespace(inventory=inv, bootstrap_reps=1000, bootstrap_seed=2026111801)
    out = joint.execute(args, scorer, sem, {'scope': 'SYNTHETIC PIPELINE QA ONLY'},
                        {'strict': strict_info, 'semantic': sem_info}, np)
    report = joint.read_json(out / 'report.json')
    assert report['status'] == 'S1_JOINT_ANALYSIS_COMPLETE'
    assert report['coverage']['evaluations_including_nested_length'] == 8900
    for sp, (n, _) in joint.SPLITS.items():
        assert report['results']['42'][sp]['semantic']['matrix']['CC'] == n
        assert report['results']['43'][sp]['semantic']['matrix']['UU'] == n
        assert report['results']['44'][sp]['semantic']['matrix']['CW'] == n
        assert report['results']['45'][sp]['semantic']['matrix']['CC'] == n
        assert report['results']['45'][sp]['strict']['matrix']['CU'] == n
    for line in (out / 'sha256sums.txt').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        assert joint.sha256(out / filename) == digest
    assert (out / 'five_run_summary.csv').is_file()
    print('SYNTHETIC PIPELINE QA PASS: output files/hash manifest checked; no empirical results inferred.', flush=True)
print('ALL LOCAL QA PASSED: actual historical runs 6/6; synthetic end-to-end 1/1; no model/GPU imports.')
