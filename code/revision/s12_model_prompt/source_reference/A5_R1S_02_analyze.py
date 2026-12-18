#!/usr/bin/env python3
"""CPU-only paired post-hoc schema-prompt sensitivity; no prediction repair."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys

sys.dont_write_bytecode = True
CONDITIONS = ('gemma31b_unadapted', 'gemma31b_sft_seed101',
              'gemma31b_sft_seed102', 'gemma31b_sft_seed103', 'gemma12b_unadapted')
BOOTSTRAP_N = 50000
BOOTSTRAP_SEED = 2026120601
STATUS = 'R1S02_SCHEMA_SENSITIVITY_ANALYZED'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(part)
    return h.hexdigest()


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def pairs(items):
    out = {}
    for k, v in items:
        need(k not in out, 'Duplicate JSON key: ' + str(k))
        out[k] = v
    return out


def loads(text):
    return json.loads(text, object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def read(path):
    return loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    result = []
    with Path(path).open('rb') as stream:
        for line in stream:
            need(line.endswith(b'\n') and line.strip(), 'Incomplete/blank JSONL line: ' + str(path))
            value = loads(line.decode('utf-8'))
            need(isinstance(value, dict), 'JSONL row must be object')
            result.append(value)
    return result


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), 'Missing or linked file: ' + str(path))
    need(sha(path) == expected, 'Hash mismatch: ' + str(path))
    return path.resolve()


def child(root, rel):
    need(isinstance(rel, str) and rel and '\\' not in rel and ':' not in rel, 'Unsafe manifest path')
    rel = Path(rel)
    need(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe manifest path')
    result = Path(root) / rel
    result.resolve(strict=True).relative_to(Path(root).resolve(strict=True))
    return result


def module(path, name, expected):
    path = checked(path, expected)
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def rate(n, d):
    return {'numerator': int(n), 'denominator': int(d), 'percent': 100.0 * n / d if d else None}


def label(correct, unusable):
    return 'U' if unusable else ('C' if correct else 'W')


def score_rows(core, refs, raw, strict, semantic, boundary):
    """Use the old scorer for every metric; add explicit strict/semantic diagnostics."""
    core._prediction_boundary = boundary
    packed, scored = core.score_condition_rows(refs, raw, strict, semantic)
    joint = {'semantic': Counter(), 'strict': Counter()}
    extras = Counter()
    for ref, row, result in scored:
        need('prediction_boundary' in result, 'Old analyzer lacks verified one-EOS scoring boundary')
        s, m = result['strict'], result['semantic']
        syntax, pred, duplicates, _ = strict.strict_load(result['prediction_boundary']['scoring_text'])
        strict_unusable = not (syntax and not duplicates and isinstance(pred, dict)
                                and strict.records_typed(pred.get('state_changes')))
        sr = label(s['records_correct'], strict_unusable)
        sj = label(s['validity_correct'], s['unscored_validity'])
        mr = label(m['records_correct'], m['records_unusable'])
        mj = label(m['validity_correct'], m['validity_unscored'])
        joint['strict'][f'R{sr}/J{sj}'] += 1
        joint['semantic'][f'R{mr}/J{mj}'] += 1
        extras['strict_unscored_validity'] += int(s['unscored_validity'])
        extras['semantic_unscored_validity'] += int(m['validity_unscored'])
        extras['strict_unusable_records'] += int(strict_unusable)
        extras['semantic_unusable_records'] += int(m['records_unusable'])
        extras['internally_consistent_but_not_StrictEM'] += int(s['internally_consistent'] and not s['complete_correct'])
        result['joint_states'] = {'strict': f'R{sr}/J{sj}', 'semantic': f'R{mr}/J{mj}'}
    for k, n in extras.items():
        packed[k] = rate(n, len(refs))
    return packed, scored, {mode: {f'R{r}/J{j}': rate(count[f'R{r}/J{j}'], len(refs))
        for r in 'CWU' for j in 'CWU'} for mode, count in joint.items()}


def validate_order(core, raw, refs, condition):
    need(len(raw) == len(refs) == 768, 'Every condition must have all 768 rows')
    core.validate_output_rows(raw, refs, condition, 'n1_structural')


def regression_check(actual, expected):
    """Compare legacy count/denominator metrics, not rounded floating formatting."""
    checked_count = 0
    for key, value in expected.items():
        if isinstance(value, dict) and {'numerator', 'denominator'} <= set(value):
            need(key in actual and actual[key]['numerator'] == value['numerator']
                 and actual[key]['denominator'] == value['denominator'], 'Old scoring regression differs: ' + key)
            checked_count += 1
    need(checked_count >= 18, 'Too few old metric regression comparisons')
    return checked_count


def transitions(old, new):
    out = {}
    for name, source, correct, unusable in (
        ('StrictEM', 'strict', 'complete_correct', None),
        ('SemV', 'semantic', 'validity_correct', 'validity_unscored'),
        ('SemR', 'semantic', 'records_correct', 'records_unusable'),
        ('typed_schema', 'strict', 'typed_schema_valid', None),
        ('internal_consistency', 'strict', 'internally_consistent', None)):
        table = Counter()
        for (_, _, left), (_, _, right) in zip(old, new):
            def state(item):
                value = item[source]
                return label(value[correct], value[unusable] if unusable else False)
            table[state(left) + '->' + state(right)] += 1
        out[name] = dict(sorted(table.items()))
    return out


def protocol_stats(core, refs, raw, strict, semantic, boundary, groups):
    bypid = defaultdict(list)
    for i, ref in enumerate(refs):
        bypid[ref['protocol_id']].append(i)
    per = {}
    for group in groups:
        idx = bypid[group['protocol_id']]
        need(len(idx) == 8, 'Protocol denominator differs')
        metric, _, _ = score_rows(core, [refs[i] for i in idx], [raw[i] for i in idx], strict, semantic, boundary)
        per[group['protocol_id']] = {k: v for k, v in metric.items() if isinstance(v, dict) and 'numerator' in v}
    return per


def bootstrap(per_protocol, groups, replicates=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    import numpy as np
    pids = [g['protocol_id'] for g in groups]
    need(len(pids) == len(set(pids)) == 96, 'Expected 96 unique protocols')
    strata = defaultdict(list)
    for i, group in enumerate(groups):
        strata[group['stratum']].append(i)
    need(len(strata) == 3 and all(len(v) == 32 for v in strata.values()), 'Expected three strata of 32')
    rng = random.Random(seed)
    counts = np.zeros((replicates, 96), dtype=np.int16)
    for draw in range(replicates):
        for key in sorted(strata):
            pool = strata[key]
            for _ in pool:
                counts[draw, pool[rng.randrange(len(pool))]] += 1
    counts = counts.astype(float)
    names = list(per_protocol['new'][CONDITIONS[0]][pids[0]])
    intervals, point = {}, {}
    for metric in names:
        samples, observed = {}, {}
        for policy in ('old', 'new'):
            for condition in CONDITIONS:
                stat = per_protocol[policy][condition]
                nums = np.asarray([stat[p][metric]['numerator'] for p in pids], dtype=float)
                dens = np.asarray([stat[p][metric]['denominator'] for p in pids], dtype=float)
                need(dens.sum() > 0 and np.all(dens > 0), 'Zero protocol metric denominator: ' + metric)
                samples[policy, condition] = 100.0 * (counts @ nums) / (counts @ dens)
                observed[policy, condition] = 100.0 * float(nums.sum()) / float(dens.sum())
        for condition in CONDITIONS:
            key = condition + '/schema_minus_original/' + metric
            values = samples['new', condition] - samples['old', condition]
            delta = observed['new', condition] - observed['old', condition]
            intervals[key] = {'delta_pp': delta, 'interval_95_pp': np.quantile(values, [.025, .975]).tolist(), 'descriptive_only': True}
        # Fixed runs receive equal weight; all protocols and draws stay paired.
        key = 'new_prompt/mean_three_sft_minus_unadapted31b/' + metric
        values = sum(samples['new', c] for c in CONDITIONS[1:4]) / 3 - samples['new', CONDITIONS[0]]
        delta = sum(observed['new', c] for c in CONDITIONS[1:4]) / 3 - observed['new', CONDITIONS[0]]
        intervals[key] = {'delta_pp': delta, 'interval_95_pp': np.quantile(values, [.025, .975]).tolist(), 'descriptive_only': True}
        point[metric] = {'old': {c: observed['old', c] for c in CONDITIONS},
                         'new': {c: observed['new', c] for c in CONDITIONS}}
    return {'replicates': replicates, 'seed': seed, 'strata': {k: len(v) for k, v in strata.items()},
        'resampling': 'shared protocol-stratified draws for all conditions, prompts and metrics; percentile',
        'interval_scope': 'approximate descriptive 95%; fixed checkpoints; no new-seed uncertainty; no multiplicity-adjusted claims',
        'paired_intervals': intervals, 'point_estimates_percent': point}


def load_context(binding_path):
    binding_path = Path(binding_path)
    binding = read(binding_path)
    need(binding['format'] == 'R1S02_BINDING_V1', 'Wrong sensitivity binding format')
    bound = dict(binding['files_sha256'])
    bound.update(binding['implementation_sha256'])
    need(bound.get(str(Path(__file__).resolve())) == sha(__file__), 'Analyzer source not bound')
    for path, expected in bound.items(): checked(path, expected)
    prep = Path(binding['preparation_dir'])
    for name in ('candidate_inputs.jsonl', 'references.jsonl', 'protocol_groups.json', 'preparation_report.json'):
        need(str((prep / name).resolve()) in bound, 'Preparation file not bound: ' + name)
    report = read(prep / 'preparation_report.json')
    need(report['status'] == 'R1S01_SCHEMA_INPUTS_AND_TOKENS_READY_RUNNER_PENDING', 'Preparation not ready')
    core = module(binding['old_analyzer_path'], '_r1s_legacy_analysis', binding['old_analyzer_sha256'])
    strict = core.import_strict(checked(binding['strict_scorer_path'], binding['strict_scorer_sha256']))
    semantic = core.compile_semantic_function(checked(binding['semantic_scorer_path'], binding['semantic_scorer_sha256']))
    core._strict = strict
    boundary_module = module(binding['boundary_helper_path'], '_r1s_boundary', binding['boundary_helper_sha256'])
    spec = binding['prediction_boundary']
    need(digest(spec) == binding['prediction_boundary_spec_sha256'], 'Prediction-boundary spec differs')
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['USE_HUB_KERNELS'] = '0'
    boundary = boundary_module.load_boundary(spec, binding['source_guard'])
    refs = [core.normalize_reference(row, 'n1_structural') for row in rows(prep / 'references.jsonl')]
    groups = read(prep / 'protocol_groups.json')
    inputs = rows(prep / 'candidate_inputs.jsonl')
    need([r['trace_id'] for r in refs] == [r['trace_id'] for r in inputs] and len(refs) == 768, 'Prepared reference order differs')
    need({t for g in groups for t in g['trace_ids']} == {r['trace_id'] for r in refs}, 'Group coverage differs')
    old_root = Path(binding['old_run_dir'])
    old_receipt = read(old_root / 'analysis/analysis_complete.json')
    need(old_receipt['status'] == 'R1_FORMAL_ANALYSIS_COMPLETE' and old_receipt['n_output_rows'] == 10080,
         'Old R1 analysis completion differs')
    old_analysis_path = checked(old_root / 'analysis/analysis.json', old_receipt['analysis_json_sha256'])
    old_analysis = read(old_analysis_path)
    need(stable(old_analysis['prediction_boundary']) == stable(spec), 'Old and new scoring boundary differ')
    old_manifest = read(checked(old_root / 'outputs_manifest.json', old_receipt['outputs_manifest_sha256']))
    return binding_path, binding, bound, core, strict, semantic, boundary, refs, groups, inputs, old_root, old_analysis, old_manifest


def preflight(binding_path):
    (_, binding, bound, core, strict, semantic, boundary, refs, _, _, old_root,
     old_analysis, old_manifest) = load_context(binding_path)
    checked_conditions = set()
    comparisons = 0
    for item in old_manifest['items']:
        if item['split'] != 'n1_structural': continue
        condition = item['condition_id']
        need(condition in CONDITIONS and condition not in checked_conditions, 'Old duplicate/unknown condition')
        raw_path = checked(child(old_root, item['path']), item['sha256'])
        raw = rows(raw_path)
        validate_order(core, raw, refs, condition)
        metrics, _, _ = score_rows(core, refs, raw, strict, semantic, boundary)
        comparisons += regression_check(metrics, old_analysis['conditions'][condition]['n1_structural'])
        checked_conditions.add(condition)
        print('[old score regression]', condition, '768/768 PASS', flush=True)
    need(checked_conditions == set(CONDITIONS), 'Incomplete old condition coverage')
    for path, expected in bound.items(): checked(path, expected)
    print('R1S02_ANALYZER_PREFLIGHT_PASS; old metric comparisons:', comparisons,
          '; new outputs: 0; no model loaded.', flush=True)
    return {'status': 'R1S02_ANALYZER_PREFLIGHT_PASS', 'old_metric_comparisons': comparisons,
            'new_outputs': 0, 'binding_sha256': sha(binding_path)}


def run(binding_path, manifest_path, out):
    manifest_path, out = Path(manifest_path), Path(out)
    need(not out.exists(), 'Analysis directory exists; preserve it and use a new directory')
    (binding_path, binding, bound, core, strict, semantic, boundary, refs, groups, inputs, old_root,
     old_analysis, old_manifest) = load_context(binding_path)
    manifest = read(manifest_path)
    need(manifest['format'] == 'R1S02_OUTPUTS_MANIFEST_V1' and manifest['post_hoc'] is True,
         'Wrong sensitivity output manifest format/scope')
    need(manifest['binding_sha256'] == sha(binding_path), 'Manifest sensitivity binding differs')
    need([(x['condition_id'], x['split'], x['rows']) for x in manifest['items']]
         == [(c, 'n1_structural', 768) for c in CONDITIONS], 'Manifest coverage/order differs')
    raw = {'old': {}, 'new': {}}
    for policy, man, root in (('old', old_manifest, old_root), ('new', manifest, manifest_path.parent)):
        for item in man['items']:
            if item['split'] != 'n1_structural': continue
            condition = item['condition_id']
            need(condition in CONDITIONS and condition not in raw[policy], 'Duplicate/unknown condition')
            path = checked(child(root, item['path']), item['sha256'])
            bound[str(path)] = item['sha256']
            if policy == 'new':
                completion = checked(child(root, item['job_complete_path']), item['job_complete_sha256'])
                done = read(completion)
                need(done['status'] == 'R1S02_JOB_COMPLETE' and done['binding_sha256'] == sha(binding_path)
                     and done['raw_outputs_sha256'] == item['sha256'] and done['row_count'] == 768
                     and done['condition_id'] == condition, 'New job completion identity differs')
                bound[str(completion)] = item['job_complete_sha256']
            raw[policy][condition] = rows(path)
            validate_order(core, raw[policy][condition], refs, condition)
        need(set(raw[policy]) == set(CONDITIONS), 'Incomplete conditions')
    out.mkdir(parents=True)
    (out / 'details').mkdir()
    results, sufficient, scored_by = {}, {}, {}
    regression_count = 0
    for policy in ('old', 'new'):
        results[policy], sufficient[policy], scored_by[policy] = {}, {}, {}
        for condition in CONDITIONS:
            metrics, scored, joint = score_rows(core, refs, raw[policy][condition], strict, semantic, boundary)
            if policy == 'old':
                regression_count += regression_check(metrics, old_analysis['conditions'][condition]['n1_structural'])
            results[policy][condition] = {'metrics': metrics, 'joint_errors': joint, 'lengths': {}}
            for length in (4, 8):
                idx = [i for i, row in enumerate(inputs) if row['actual_length'] == length]
                need(len(idx) == 384, 'Length denominator differs')
                lm, _, lj = score_rows(core, [refs[i] for i in idx], [raw[policy][condition][i] for i in idx], strict, semantic, boundary)
                results[policy][condition]['lengths'][str(length)] = {'metrics': lm, 'joint_errors': lj}
            scored_by[policy][condition] = scored
            sufficient[policy][condition] = protocol_stats(core, refs, raw[policy][condition], strict, semantic, boundary, groups)
            with (out / 'details' / (policy + '__' + condition + '.jsonl')).open('x', encoding='utf-8', newline='\n') as stream:
                for ref, row, score in scored:
                    stream.write(stable({**row, 'prediction_boundary': score['prediction_boundary'],
                        'strict': score['strict'], 'semantic': score['semantic'], 'joint_states': score['joint_states']}) + '\n')
            print('[scored]', policy, condition, '768/768', flush=True)
    paired_transitions = {c: transitions(scored_by['old'][c], scored_by['new'][c]) for c in CONDITIONS}
    print('[bootstrap] 50000 shared protocol-stratified draws; descriptive only', flush=True)
    uncertainty = bootstrap(sufficient, groups)
    summary = {'status': STATUS, 'binding_sha256': sha(binding_path), 'outputs_manifest_sha256': sha(manifest_path),
        'study_type': 'post-hoc schema/output-semantics prompt sensitivity, not independent confirmation',
        'new_outputs': 3840, 'old_comparison_outputs': 3840, 'unique_inputs': 768, 'protocol_units': 96,
        'results': results, 'bootstrap': uncertainty, 'paired_transitions': paired_transitions,
        'old_scoring_regression_comparisons': regression_count,
        'prediction_boundary_spec_sha256': binding['prediction_boundary_spec_sha256'],
        'limitations': ['Output contract includes semantic clarification; effect is not pure serialization causality.',
            'Unscored strict validity and unscored semantic validity are separate quantities.',
            'Original primary result and outputs are preserved; this is a separate post-hoc analysis.',
            'All failure/budget/malformed outputs remain in fixed denominators.',
            'All comparisons concern these fixed checkpoints; no seed-population inference.',
            'Intervals are descriptive approximate95; no confirmatory or multiplicity-adjusted claims.']}
    save(out / 'protocol_sufficient_statistics.json', sufficient)
    save(out / 'analysis.json', summary)
    lines = ['=== R1S.02 SCHEMA-EXPLICIT PROMPT SENSITIVITY ===', 'status: ' + STATUS,
        'Complete: 5 conditions x768 =3840 new outputs; same768 inputs /96 protocols /384 pairs.',
        'Post-hoc sensitivity; original outputs/primary analysis unchanged. No new training.',
        'Old scoring regression comparisons: ' + str(regression_count) + ' PASS.',
        'condition / prompt / StrictEM / SemV / SemR / SemJ / schema / consistency / strict_Uvalid / semantic_Uvalid / budget_hits']
    for condition in CONDITIONS:
        for policy in ('old', 'new'):
            m = results[policy][condition]['metrics']
            keys = ('StrictEM','SemV','SemR','SemJ','typed_schema','internal_consistency',
                    'strict_unscored_validity','semantic_unscored_validity','token_limit_hits')
            lines.append(condition + ' / ' + policy + ' / ' + ' / '.join(f"{m[k]['percent']:.4f}" for k in keys))
    lines += ['--- StrictEM paired differences, descriptive approximate95 intervals (pp) ---']
    for key, value in uncertainty['paired_intervals'].items():
        if key.endswith('/StrictEM'):
            lo, hi = value['interval_95_pp']; lines.append(f"{key}: {value['delta_pp']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    lines += ['Strict Uvalid counts missing is_valid; semantic Uvalid uses the frozen alias mapping.',
              'This is prompt sensitivity; do not attribute all improvement to formatting alone.',
              'Saved: ' + str(out / 'analysis.json')]
    with (out / 'summary.txt').open('x', encoding='utf-8', newline='\n') as stream: stream.write('\n'.join(lines)+'\n')
    for path, expected in bound.items(): checked(path, expected)
    receipt = {'status': STATUS, 'binding_sha256': sha(binding_path), 'outputs_manifest_sha256': sha(manifest_path),
        'new_output_rows': 3840, 'old_comparison_rows': 3840, 'old_scoring_regression_comparisons': regression_count,
        'files_sha256': {str(p.relative_to(out)).replace('\\','/'): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    save(out / 'analysis_complete.json', receipt)
    print('\n'.join(lines), flush=True)
    return summary


def self_test():
    need(label(True, False) == 'C' and label(False, False) == 'W' and label(False, True) == 'U', 'Joint-state labels differ')
    need(rate(0, 0)['percent'] is None and rate(1, 4)['percent'] == 25.0, 'Denominators differ')
    groups = [{'protocol_id': 'p'+str(i), 'stratum': str(i//32)} for i in range(96)]
    per = {policy: {c: {g['protocol_id']: {'StrictEM': rate(4 if policy == 'old' else 6, 8)}
        for g in groups} for c in CONDITIONS} for policy in ('old','new')}
    b = bootstrap(per, groups, replicates=20, seed=1)
    for key, value in b['paired_intervals'].items():
        expected = 25.0 if '/schema_minus_original/' in key else 0.0
        need(value['delta_pp'] == expected and value['interval_95_pp'] == [expected, expected], 'Paired bootstrap mismatch')
    print('R1S02 analyzer constructed self-tests PASS; no server data/model used', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--binding', type=Path)
    parser.add_argument('--outputs-manifest', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.self_test: self_test(); return
    if args.preflight:
        need(args.binding, 'Supply --binding for preflight')
        preflight(args.binding)
        return
    need(args.binding and args.outputs_manifest and args.output_dir, 'Supply binding, outputs manifest and output dir')
    run(args.binding, args.outputs_manifest, args.output_dir)


if __name__ == '__main__':
    main()
