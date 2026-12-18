"""S1: CPU-only joint-error reanalysis of five frozen historical runs.

Inputs are taken ONLY from a successful A5_S1_inventory.py report. No model
inference, training, gold-based prediction repair, or package installation.
Writes to a new unique directory and never overwrites historical outputs.
Rows of every matrix are record C/W/U; columns are judgment C/W/U.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
import traceback

STRICT_HASH = 'd162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060'
SEMANTIC_HASH = 'bc880a17bcef153bae777292244e8702a91eb292e0b9ceb0b3cb13749e596473'
SEEDS = ('42', '43', '44', '45', '46')
SPLITS = {'test_id': (360, 30), 'test_family_ood': (1200, 100),
          'test_length_ood': (220, 52)}
STATES = ('C', 'W', 'U')
CELLS = tuple(r + j for r in STATES for j in STATES)
BOOT_METRICS = ('StrictEM', 'validity', 'records', 'joint_fields',
                'records_correct_judgment_wrong', 'records_wrong_judgment_correct',
                'records_correct_judgment_unscored', 'records_unusable_judgment_correct',
                'judgment_unscored', 'records_unusable', 'FR', 'FA',
                'first_invalid_step_on_invalid', 'pair_complete')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    p = Path(path).resolve()
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha256(p)}


def verify_file(info):
    require(isinstance(info, dict) and info.get('path') and info.get('sha256'),
            'Missing source path/hash')
    actual = identity(info['path'])
    require(actual['sha256'] == info['sha256'].lower(),
            'Source drift: ' + str(info['path']))
    if 'bytes' in info:
        require(actual['bytes'] == info['bytes'], 'Source size drift: ' + str(info['path']))
    return actual


def load_frozen(path, expected, name):
    info = identity(path)
    require(info['sha256'] == expected, 'Frozen helper mismatch; do NOT replace it: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    require(spec is not None and spec.loader is not None, 'Cannot import frozen helper')
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module, info


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prediction_rows(path):
    # Match the inventory's UTF-8/BOM contract without modifying frozen helpers.
    with Path(path).open(encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                require(isinstance(row, dict), 'Prediction row is not an object at line ' + str(lineno))
                yield lineno, row


def certify_protocol_identity(row, seen):
    # Called only after input_initial_state has certified the rendered sections.
    text = row['messages'][1]['content']
    protocol = text[len('PROTOCOL:\n'):].split('\n\nTRACE:\n')[0]
    digest = hashlib.sha256(protocol.encode()).hexdigest()
    pid = row['protocol_id']
    require(pid not in seen or seen[pid] == digest,
            'One protocol_id maps to different rendered rules: ' + pid)
    seen[pid] = digest


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8')


def write_csv(path, rows):
    require(bool(rows), 'Empty output table: ' + str(path))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def input_initial_state(row, gold):
    """Read initial state from INPUT, validate rules by replay; never infer from gold."""
    msgs = row.get('messages')
    require(isinstance(msgs, list) and [m.get('role') for m in msgs] ==
            ['system', 'user', 'assistant'], 'Unexpected reference message roles')
    require(all(isinstance(m.get('content'), str) for m in msgs), 'Nontext reference message')
    text = msgs[1]['content']
    require(text.startswith('PROTOCOL:\n') and text.count('PROTOCOL:\n') == 1 and
            text.count('\n\nTRACE:\n') == 1 and text.count('\n\nTASK:\n') == 1,
            'Ambiguous input protocol/trace sections')
    protocol, rest = text[len('PROTOCOL:\n'):].split('\n\nTRACE:\n')
    trace, task = rest.split('\n\nTASK:\n')
    require(task == 'Determine the protocol state trajectory and validity. Return only the requested JSON object.',
            'Unexpected historical task instruction')
    fields, transitions, in_rules = {}, {}, False
    for line in protocol.splitlines():
        if line == 'transitions:':
            require(not in_rules, 'Duplicate transitions section')
            in_rules = True
        elif in_rules:
            m = re.fullmatch(r'  (\S+) \+ (\S+) -> (\S+)', line)
            require(m is not None, 'Unrecognized rendered transition')
            source, event, target = m.groups()
            require((source, event) not in transitions, 'Duplicate deterministic transition')
            transitions[source, event] = target
        else:
            require(': ' in line, 'Unrecognized protocol field')
            key, value = line.split(': ', 1)
            require(key not in fields, 'Duplicate protocol field')
            fields[key] = value
    require(set(fields) == {'protocol_id', 'states', 'initial_state', 'terminal_states', 'events'}
            and transitions, 'Incomplete rendered protocol')
    require(fields['protocol_id'] == row['protocol_id'], 'Rendered protocol ID mismatch')
    states, events = fields['states'].split(', '), fields['events'].split(', ')
    require(len(states) == len(set(states)) and len(events) == len(set(events)),
            'Duplicate state/event declaration')
    initial = fields['initial_state']
    require(initial in states, 'Undeclared initial state')
    require(all(x in states for x in fields['terminal_states'].split(', ')), 'Undeclared terminal')
    require(all(s in states and t in states and e in events for (s, e), t in transitions.items()),
            'Undeclared transition symbol')
    lines = trace.splitlines()
    require(len(lines) >= 3 and lines[:2] == ['initial_state: ' + initial, 'events:'],
            'Trace initial state mismatch')
    current, changes, bad = initial, [], None
    for step, line in enumerate(lines[2:], 1):
        m = re.fullmatch(r'  (\d+)\. (\S+)', line)
        require(m is not None and int(m[1]) == step, 'Invalid trace step')
        if bad is None:
            target = transitions.get((current, m[2]))
            if target is None:
                bad = step
            else:
                changes.append({'step': step, 'from': current, 'to': target})
                current = target
    replay = {'is_valid': bad is None, 'state_changes': changes, 'first_invalid_step': bad}
    require(stable(replay) == stable(gold), 'Input rule replay disagrees with gold: ' + row['trace_id'])
    return initial


def rate(numerator, denominator):
    require(0 <= numerator <= denominator, 'Invalid rate counts')
    return {'numerator': int(numerator), 'denominator': int(denominator),
            'percent': 100.0 * numerator / denominator if denominator else None}


def state(correct, unusable):
    require(not (correct and unusable), 'Correct field marked unusable')
    return 'U' if unusable else ('C' if correct else 'W')


def score_trace(seed, split, row, gold, pair_id, raw, initial, scorer, semantic_helper):
    strict = scorer.score_one(gold, raw)
    semantic = semantic_helper.semantic_fields(
        {'label': gold, 'protocol': {'initial_state': initial}}, raw, scorer)
    syntax, parsed, duplicates, _ = scorer.strict_load(raw)
    strict_r_usable = (syntax and isinstance(parsed, dict) and not duplicates and
                       scorer.records_typed(parsed.get('state_changes')))
    j_strict = state(strict['validity_correct'], strict['unscored_validity'])
    r_strict = state(strict['records_correct'], not strict_r_usable)
    j_sem = state(semantic['validity_correct'], semantic['validity_unscored'])
    r_sem = state(semantic['records_correct'], semantic['records_unusable'])
    return {'seed': seed, 'split': split, 'trace_id': row['trace_id'],
            'protocol_id': row['protocol_id'], 'pair_id': pair_id, 'gold_valid': gold['is_valid'],
            'input_initial_state': initial, 'raw_prediction_sha256': hashlib.sha256(raw.encode()).hexdigest(),
            'strict': dict(strict, R=r_strict, J=j_strict, cell=r_strict+j_strict),
            'semantic': dict(semantic, R=r_sem, J=j_sem, cell=r_sem+j_sem)}


def summarize(rows, mode, include_pairs=True):
    n = len(rows)
    counts = Counter(r[mode]['cell'] for r in rows)
    matrix = {c: counts[c] for c in CELLS}
    require(sum(matrix.values()) == n, 'Joint matrix denominator failed')
    nv = sum(r['gold_valid'] for r in rows)
    ni = n - nv
    rc = sum(matrix['C'+j] for j in STATES)
    jc = sum(matrix[r+'C'] for r in STATES)
    ju = sum(matrix[r+'U'] for r in STATES)
    ru = sum(matrix['U'+j] for j in STATES)
    fr = sum(r[mode]['false_rejection'] for r in rows)
    fa = sum(r[mode]['false_acceptance'] for r in rows)
    unscored_valid = sum(r['gold_valid'] and r[mode]['J'] == 'U' for r in rows)
    unscored_invalid = sum(not r['gold_valid'] and r[mode]['J'] == 'U' for r in rows)
    require(n-jc == fr+fa+unscored_valid+unscored_invalid, 'Validity/FR/FA/U identity failed')
    pairs = defaultdict(list)
    if include_pairs:
        for r in rows:
            pairs[r['pair_id']].append(r)
        for pid, members in pairs.items():
            require(len(members) == 2 and {r['gold_valid'] for r in members} == {True, False} and
                    len({r['protocol_id'] for r in members}) == 1, 'Invalid complete pair: ' + pid)
    metrics = {
        'StrictEM': rate(sum(r['strict']['complete_correct'] for r in rows), n),
        'validity': rate(jc, n), 'records': rate(rc, n), 'joint_fields': rate(matrix['CC'], n),
        'records_correct_judgment_wrong': rate(matrix['CW'], n),
        'records_wrong_judgment_correct': rate(matrix['WC'], n),
        'records_correct_judgment_unscored': rate(matrix['CU'], n),
        'records_unusable_judgment_correct': rate(matrix['UC'], n),
        'judgment_unscored': rate(ju, n), 'records_unusable': rate(ru, n),
        'FR': rate(fr, nv), 'FA': rate(fa, ni),
        'judgment_unscored_on_valid': rate(unscored_valid, nv),
        'judgment_unscored_on_invalid': rate(unscored_invalid, ni),
        'first_invalid_step_on_invalid': rate(sum(r['strict']['invalid_step_correct']
                                                 for r in rows if not r['gold_valid']), ni),
        'judgment_wrong_given_records_correct': rate(matrix['CW'], rc),
        'judgment_unscored_given_records_correct': rate(matrix['CU'], rc),
        'records_wrong_given_judgment_correct': rate(matrix['WC'], jc),
        'records_unusable_given_judgment_correct': rate(matrix['UC'], jc),
    }
    if include_pairs:
        metrics['pair_complete'] = rate(sum(all(r['strict']['complete_correct'] for r in members)
                                            for members in pairs.values()), len(pairs))
    return {'count': n, 'gold_valid': nv, 'gold_invalid': ni,
            'protocols': len({r['protocol_id'] for r in rows}),
            'pairs': len(pairs) if include_pairs else None, 'matrix': matrix, 'metrics': metrics}


def bootstrap_protocols(protocol_summaries, reps, seed, np):
    """Same protocol resample for all five checkpoints; aggregate counts, not rates."""
    protocols = sorted(protocol_summaries[SEEDS[0]])
    require(all(sorted(protocol_summaries[s]) == protocols for s in SEEDS),
            'Checkpoints do not share the same protocols')
    nums = np.array([[[protocol_summaries[s][p]['metrics'][m]['numerator'] for m in BOOT_METRICS]
                      for s in SEEDS] for p in protocols], dtype=np.float64)
    dens = np.array([[[protocol_summaries[s][p]['metrics'][m]['denominator'] for m in BOOT_METRICS]
                      for s in SEEDS] for p in protocols], dtype=np.float64)
    p = len(protocols)
    require(p > 0 and bool(np.all(dens.sum(axis=0) > 0)), 'Missing bootstrap denominator')
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, len(SEEDS), len(BOOT_METRICS)), dtype=np.float64)
    for start in range(0, reps, 256):
        size = min(256, reps-start)
        weights = rng.multinomial(p, np.full(p, 1.0/p), size=size)
        ns = (weights @ nums.reshape(p, -1)).reshape(size, len(SEEDS), -1)
        ds = (weights @ dens.reshape(p, -1)).reshape(size, len(SEEDS), -1)
        require(bool(np.all(ds > 0)), 'Undefined resampled denominator; no silent dropping permitted')
        draws[start:start+size] = 100.0 * ns / ds
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    mean_ci = np.percentile(draws.mean(axis=1), [2.5, 97.5], axis=0)
    return {'unit': 'protocol_id within split; all paired traces retained',
            'method': 'exploratory percentile bootstrap, 95%, no multiplicity adjustment',
            'replicates': reps, 'rng_seed': seed, 'protocol_count': p,
            'cross_run_policy': 'one common protocol draw across five fixed checkpoints; not seed resampling',
            'per_seed': {s: {m: [float(ci[0, i, k]), float(ci[1, i, k])]
                             for k, m in enumerate(BOOT_METRICS)} for i, s in enumerate(SEEDS)},
            'fixed_checkpoint_mean': {m: [float(mean_ci[0, k]), float(mean_ci[1, k])]
                                      for k, m in enumerate(BOOT_METRICS)}}


def self_test(scorer, semantic_helper, np):
    passed = []
    def check(name, ok):
        require(ok, 'SELF-TEST FAILED: ' + name)
        passed.append(name)
    gold = {'is_valid': True, 'state_changes': [{'step': 1, 'from': 'S0', 'to': 'S1'}],
            'first_invalid_step': None}
    invalid = {'is_valid': False, 'state_changes': [], 'first_invalid_step': 1}
    row = {'trace_id': 'p_pair_valid', 'protocol_id': 'p'}
    def score(raw, g=gold):
        return score_trace('42', 'fixture', row, g, 'p_pair', raw, 'S0', scorer, semantic_helper)
    fixtures = []
    for rs in STATES:
        for js in STATES:
            pred = {'first_invalid_step': None}
            if rs != 'U':
                pred['state_changes'] = gold['state_changes'] if rs == 'C' else []
            if js != 'U':
                pred['is_valid'] = js == 'C'
            r = score(stable(pred))
            check('matrix_' + rs+js, all(r[m]['cell'] == rs+js for m in ('strict', 'semantic')))
            fixtures.append(r)
    for mode in ('strict', 'semantic'):
        result = summarize(fixtures, mode, False)
        check(mode+'_matrix_counts', result['matrix'] == {c: 1 for c in CELLS})
        check(mode+'_conditional_keeps_U', result['metrics']['judgment_wrong_given_records_correct'] == rate(1, 3))
    for raw in ('', 'not JSON', '[]', '{"is_valid":true,"is_valid":true}',
                '{"is_valid":NaN}', '{"state_changes":[{"step":true,"from":"S0","to":"S1"}]}'):
        r = score(raw)
        check('unusable_'+str(len(passed)), r['semantic']['cell'] == 'UU')
    r = score('{"is_valid":true,"valid":false,"state_changes":[{"step":1,"from":"S0","to":"S1"}]}')
    check('semantic_can_reject_alias_conflict', r['strict']['cell'] == 'CC' and r['semantic']['cell'] == 'CU')
    r = score('{"valid":true,"trajectory":["S0","S1"]}')
    check('compatible_trajectory', r['strict']['cell'] == 'UU' and r['semantic']['cell'] == 'CC')
    check('wrong_initial_not_repaired', score('{"valid":true,"trajectory":["WRONG","S1"]}')['semantic']['R'] == 'U')
    r = score('{"valid":false,"trajectory":["S0"]}', invalid)
    check('empty_invalid_prefix_usable', r['semantic']['cell'] == 'CC')
    r = score('{"is_valid":true,"state_changes":null,"trajectory":["S0","S1"]}')
    check('malformed_primary_no_fallback', r['semantic']['cell'] == 'UC')
    r = score(stable(dict(gold, first_invalid_step=2)))
    check('CC_not_StrictEM', r['semantic']['cell'] == 'CC' and not r['strict']['complete_correct'])
    check('zero_denominator_NA', rate(0, 0)['percent'] is None)
    a, b = score(stable(gold)), score(stable(invalid), invalid)
    b['trace_id'] = 'p_pair_invalid'
    check('pair_complete', summarize([a, b], 'semantic')['metrics']['pair_complete'] == rate(1, 1))
    b['strict']['complete_correct'] = False
    check('pair_partial_not_correct', summarize([a, b], 'semantic')['metrics']['pair_complete'] == rate(0, 1))
    text = ('PROTOCOL:\nprotocol_id: p\nstates: S0, S1\ninitial_state: S0\nterminal_states: S1\n'
            'events: ACK\ntransitions:\n  S0 + ACK -> S1\n\nTRACE:\ninitial_state: S0\nevents:\n  1. ACK\n\nTASK:\n'
            'Determine the protocol state trajectory and validity. Return only the requested JSON object.')
    source = dict(row, messages=[{'role': 'system', 'content': 'fixture'}, {'role': 'user', 'content': text},
                               {'role': 'assistant', 'content': stable(gold)}])
    check('input_initial_and_replay', input_initial_state(source, gold) == 'S0')
    seen = {}
    certify_protocol_identity(source, seen)
    certify_protocol_identity(source, seen)
    changed = dict(source, messages=[source['messages'][0],
                   {'role': 'user', 'content': text.replace('  S0 + ACK -> S1', '  S0 + ACK -> S0')},
                   source['messages'][2]])
    try:
        certify_protocol_identity(changed, seen)
    except ValueError:
        check('protocol_identity_mutation_rejected', True)
    else:
        check('protocol_identity_mutation_rejected', False)
    for mutant in (text.replace('TRACE:\ninitial_state: S0', 'TRACE:\ninitial_state: S1'),
                   text.replace('protocol_id: p', 'protocol_id: wrong'),
                   text.replace('  S0 + ACK -> S1', '  S0 + ACK -> S0')):
        bad_source = dict(source, messages=[source['messages'][0], {'role': 'user', 'content': mutant}, source['messages'][2]])
        try:
            input_initial_state(bad_source, gold)
        except ValueError:
            check('source_mutation_rejected_'+str(len(passed)), True)
        else:
            check('source_mutation_rejected', False)
    fake = {s: {str(p): {'metrics': {m: rate(p, 2) for m in BOOT_METRICS}}
                for p in (0, 1, 2)} for s in SEEDS}
    bt = bootstrap_protocols(fake, 64, 731, np)
    check('shared_draw_identical_runs_no_fake_precision',
          bt['per_seed']['42'] == bt['per_seed']['46'] == bt['fixed_checkpoint_mean'])
    with tempfile.TemporaryDirectory(prefix='s1_joint_test_') as tmp:
        bom = Path(tmp) / 'bom.jsonl'
        bom.write_text(stable({'trace_id': 'fixture', 'raw_prediction': ''})+'\n', encoding='utf-8-sig')
        check('BOM_prediction_contract', list(prediction_rows(bom))[0][1]['trace_id'] == 'fixture')
        p = Path(tmp) / 'fixture.txt'
        p.write_text('before', encoding='utf-8')
        bound = identity(p)
        p.write_text('after', encoding='utf-8')
        try:
            verify_file(bound)
        except ValueError:
            check('source_drift_rejected', True)
        else:
            check('source_drift_rejected', False)
    return {'passed': len(passed), 'total': len(passed), 'cases': passed, 'scope': 'constructed only'}


def validate_inventory(report):
    require(report.get('stage') == 'S1_inventory_only' and
            report.get('status') == 'FILES_AND_REFERENCE_COVERAGE_PASS' and
            report.get('prediction_files_passed') == 15 and not report.get('issues'),
            'Inventory is not a complete PASS report')
    require(set(report.get('models', {})) == set(SEEDS) and
            set(report.get('references', {})) == set(SPLITS), 'Unexpected seed/split selection')
    require(report.get('reference_length_nesting', {}).get('status') == 'PASS', 'Reference nesting not certified')
    for s in SEEDS:
        model = report['models'][s]
        require(model.get('length_prediction_nesting', {}).get('status') == 'PASS', 'Prediction nesting not certified')
        require(not model.get('run', {}).get('fields_requiring_review'), 'Run metadata requires review')
        require(set(model.get('predictions', {})) == set(SPLITS), 'Incomplete prediction split list')
        require(all(model['predictions'][sp].get('status') == 'PASS' for sp in SPLITS),
                'Prediction inventory requires review')


def execute(args, scorer, semantic_helper, tests, helpers, np):
    inventory = read_json(args.inventory)
    validate_inventory(inventory)
    root = Path(inventory['root']).resolve()
    require(root.is_dir(), 'Project directory missing')
    parent = root / 'outputs' / 'paper_supplement'
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='s1_joint_', dir=str(parent)))
    print('Report directory:', out, flush=True)
    report = {'stage': 'S1_five_fixed_run_joint_error_reanalysis', 'version': 1, 'status': 'RUNNING',
              'self_tests': tests, 'script': identity(__file__), 'inventory': identity(args.inventory),
              'helpers': helpers, 'numpy_version': np.__version__, 'sources': [],
              'results': {}, 'five_run_summary': {}, 'protocol_bootstrap': {},
              'inference_run': False, 'old_results_modified': False,
              'historical_prompt_identity_proven': False, 'historical_weight_identity_proven': False,
              'training_independence_proven': False,
              'definitions': {
                  'matrix': 'Rows record R; columns judgment J. C=correct, W=usable but wrong, U=unusable/unscored.',
                  'strict': 'Frozen E0.2b independent field scoring; not whole-schema gating.',
                  'semantic': 'Frozen E1 compatibility aliases; no sorting/clipping/gold-based repair.',
                  'CC': 'Both fields correct; NOT necessarily complete-schema exact match.',
                  'conditional': 'R=C/J=W conditional denominator includes all R=C, including J=U; reverse analogous.',
                  'empty_records': 'A typed empty list is usable; can be correct for invalid first event.',
                  'incomplete_files': 'Coverage drift is fatal; do not silently omit or repair missing prediction rows.',
                  'failures': 'Present malformed/empty responses remain in full denominators and are U, not W.',
                  'bootstrap': '95% exploratory protocol-cluster percentile intervals, semantic metrics only; no hypothesis tests.',
                  'seed_mean': 'Arithmetic mean across these five fixed runs; SD is sample SD, not a population CI.',
                  'zero_width_interval': 'An empirical [0,0] bootstrap interval is not proof of a zero population error rate.',
                  'scope': 'Output-field disagreement is not proof of internal execute-then-decide computation.',
                  'overlap': 'Length is a nested Family slice; never add counts or treat it as independent evidence.'}}
    try:
        bound = [report['script'], report['inventory']] + list(helpers.values())
        for info in [inventory['script'], inventory['frozen_reference_reader']] + list(inventory['references'].values()):
            bound.append(verify_file(info))
        require(inventory['frozen_reference_reader']['sha256'] == STRICT_HASH, 'Inventory scorer differs')
        for s in SEEDS:
            model = inventory['models'][s]
            for info in [model[k] for k in ('adapter_weight', 'adapter_config', 'run')] + list(model['predictions'].values()):
                bound.append(verify_file(info))
        report['sources'] = list({b['path']: b for b in bound}.values())
        print('Inventory-bound source hashes: PASS', flush=True)
        refs, initials, pair_ids, protocol_hashes = {}, {}, {}, {}
        for sp, (expected_n, expected_p) in SPLITS.items():
            refs[sp] = scorer.load_reference(Path(inventory['references'][sp]['path']))
            rows, golds, pairs = refs[sp]
            require(len(rows) == expected_n and len(pairs) == expected_n//2 and
                    sum(g['is_valid'] for g in golds.values()) == expected_n//2 and
                    len({r['protocol_id'] for r in rows.values()}) == expected_p, 'Reference denominator drift: ' + sp)
            pair_ids[sp] = {tid: pid for pid, members in pairs.items() for tid in members}
            require(set(pair_ids[sp]) == set(rows), 'Pair coverage mismatch')
            initials[sp] = {tid: input_initial_state(row, golds[tid]) for tid, row in rows.items()}
            for row in rows.values():
                certify_protocol_identity(row, protocol_hashes)
        report['rendered_protocol_hashes'] = protocol_hashes
        family, length = refs['test_family_ood'][0], refs['test_length_ood'][0]
        require(all(tid in family and stable(row) == stable(family[tid]) for tid, row in length.items()),
                'Length reference no longer identical to Family')
        require(not ({r['protocol_id'] for r in refs['test_id'][0].values()} &
                     {r['protocol_id'] for r in family.values()}), 'ID/Family protocol overlap')
        print('Reference replay, input initial states and nesting: PASS', flush=True)
        all_scores, protocol_sem = {}, {sp: {} for sp in SPLITS}
        joint_table, metric_table, protocol_table, records = [], [], [], []
        for s in SEEDS:
            report['results'][s] = {}
            all_scores[s] = {}
            pred_by_split = {}
            for sp in SPLITS:
                rows, golds, pairs = refs[sp]
                pred = {}
                for lineno, item in prediction_rows(inventory['models'][s]['predictions'][sp]['path']):
                    tid = item.get('trace_id')
                    require(tid in rows and tid not in pred, 'Unknown/duplicate prediction ID')
                    require(item.get('protocol_id') == rows[tid]['protocol_id'] and
                            stable(item.get('label')) == stable(golds[tid]), 'Stored prediction identity/label mismatch')
                    require(isinstance(item.get('raw_prediction'), str), 'Raw response absent/non-string; rerun inventory')
                    pred[tid] = item
                require(set(pred) == set(rows), 'Missing prediction rows; rerun inventory')
                pred_by_split[sp] = pred
                scored = [score_trace(s, sp, row, golds[tid], pair_ids[sp][tid],
                                      pred[tid]['raw_prediction'], initials[sp][tid], scorer, semantic_helper)
                          for tid, row in rows.items()]
                records.extend(scored)
                all_scores[s][sp] = {r['trace_id']: r for r in scored}
                result = {}
                by_protocol = defaultdict(list)
                for r in scored:
                    by_protocol[r['protocol_id']].append(r)
                for mode in ('strict', 'semantic'):
                    result[mode] = summarize(scored, mode)
                    for group in ('all', 'gold_valid', 'gold_invalid'):
                        subset = scored if group == 'all' else [r for r in scored if r['gold_valid'] == (group == 'gold_valid')]
                        a = result[mode] if group == 'all' else summarize(subset, mode, False)
                        for c, count in a['matrix'].items():
                            joint_table.append(dict(seed=s, split=sp, scoring=mode, gold_group=group,
                                                    record=c[0], judgment=c[1], **rate(count, a['count'])))
                        for key, value in a['metrics'].items():
                            metric_table.append(dict(seed=s, split=sp, scoring=mode, gold_group=group, metric=key, **value))
                    proto = {p: summarize(rr, mode) for p, rr in sorted(by_protocol.items())}
                    if mode == 'semantic':
                        protocol_sem[sp][s] = proto
                    result[mode]['protocol_prevalence'] = {
                        c: rate(sum(v['matrix'][c] > 0 for v in proto.values()), len(proto)) for c in CELLS}
                    for p, a in proto.items():
                        flat = dict(seed=s, split=sp, scoring=mode, protocol_id=p, count=a['count'],
                                    gold_valid=a['gold_valid'], gold_invalid=a['gold_invalid'], pairs=a['pairs'])
                        flat.update({'n_'+k: v for k, v in a['matrix'].items()})
                        for key, value in a['metrics'].items():
                            flat.update({key+'_'+k: v for k, v in value.items()})
                        protocol_table.append(flat)
                report['results'][s][sp] = result
                v = result['semantic']['metrics']
                print(f"seed{s} {sp}: N={len(scored)} EM={v['StrictEM']['percent']:.2f} "
                      f"V={v['validity']['percent']:.2f} R={v['records']['percent']:.2f} "
                      f"RC/JW={result['semantic']['matrix']['CW']} RC/JU={result['semantic']['matrix']['CU']}", flush=True)
            fp, lp = pred_by_split['test_family_ood'], pred_by_split['test_length_ood']
            require(all(t in fp and all(stable(v.get(k)) == stable(fp[t].get(k))
                        for k in ('trace_id', 'protocol_id', 'label', 'raw_prediction')) for t, v in lp.items()),
                    'Length raw predictions no longer identical to Family')
        patterns = []
        for i, sp in enumerate(SPLITS):
            report['five_run_summary'][sp] = {}
            for mode in ('strict', 'semantic'):
                summary = {}
                keys = report['results']['42'][sp][mode]['metrics']
                for m in keys:
                    vals = {s: report['results'][s][sp][mode]['metrics'][m]['percent'] for s in SEEDS}
                    usable = list(vals.values())
                    complete = all(x is not None for x in usable)
                    summary[m] = {'per_seed_percent': vals,
                                  'mean_percent': statistics.mean(usable) if complete else None,
                                  'sample_sd_percentage_points': statistics.stdev(usable) if complete else None,
                                  'min_percent': min(usable) if complete else None,
                                  'max_percent': max(usable) if complete else None,
                                  'undefined_seed_count': sum(x is None for x in usable)}
                report['five_run_summary'][sp][mode] = summary
            print(f'Protocol-paired bootstrap: {sp}, {args.bootstrap_reps} draws (CPU only) ...', flush=True)
            report['protocol_bootstrap'][sp] = bootstrap_protocols(protocol_sem[sp], args.bootstrap_reps,
                                                                  args.bootstrap_seed+i, np)
            for tid, row in refs[sp][0].items():
                for mode in ('strict', 'semantic'):
                    items = [all_scores[s][sp][tid] for s in SEEDS]
                    record = dict(split=sp, trace_id=tid, protocol_id=row['protocol_id'],
                                  pair_id=pair_ids[sp][tid], gold_valid=refs[sp][1][tid]['is_valid'], scoring=mode)
                    record.update({'seed'+s+'_RJ': r[mode]['cell'] for s, r in zip(SEEDS, items)})
                    record.update({'n_runs_'+c: sum(r[mode]['cell'] == c for r in items) for c in CELLS})
                    record['n_runs_StrictEM'] = sum(r['strict']['complete_correct'] for r in items)
                    patterns.append(record)
        require('torch' not in sys.modules and 'transformers' not in sys.modules, 'Unexpected model runtime import')
        print('Rechecking all bound source bytes ...', flush=True)
        for source in report['sources']:
            verify_file(source)
        write_csv(out / 'joint_counts.csv', joint_table)
        write_csv(out / 'metrics.csv', metric_table)
        write_csv(out / 'protocol_metrics.csv', protocol_table)
        write_csv(out / 'five_seed_patterns.csv', patterns)
        five_run_table = []
        for sp in SPLITS:
            for mode in ('strict', 'semantic'):
                for metric, a in report['five_run_summary'][sp][mode].items():
                    ci = (report['protocol_bootstrap'][sp]['fixed_checkpoint_mean'].get(metric)
                          if mode == 'semantic' else None)
                    row = dict(split=sp, scoring=mode, metric=metric,
                               mean_percent=a['mean_percent'], sample_sd_pp=a['sample_sd_percentage_points'],
                               min_percent=a['min_percent'], max_percent=a['max_percent'],
                               fixed_checkpoint_mean_exploratory_CI95_low_percent=ci[0] if ci else None,
                               fixed_checkpoint_mean_exploratory_CI95_high_percent=ci[1] if ci else None,
                               undefined_seed_count=a['undefined_seed_count'])
                    row.update({'seed'+s+'_percent': v for s, v in a['per_seed_percent'].items()})
                    five_run_table.append(row)
        write_csv(out / 'five_run_summary.csv', five_run_table)
        with (out / 'per_trace.jsonl').open('w', encoding='utf-8') as f:
            for r in records:
                f.write(stable(r) + '\n')
        report['status'] = 'S1_JOINT_ANALYSIS_COMPLETE'
        report['coverage'] = {'prediction_files': 15, 'evaluations_including_nested_length': len(records),
                              'unique_inputs_per_run_excluding_nested_length': 1560,
                              'evaluations_excluding_nested_length': 7800,
                              'source_hashes_rechecked_after_analysis': True}
        write_json(out / 'report.json', report)
        lines = ['=== S1 FIVE-FIXED-RUN JOINT ERROR AUDIT ===',
                 'status: S1_JOINT_ANALYSIS_COMPLETE',
                 '15/15 files; all samples retained; CPU only; no inference or old-result modification.',
                 'R=records, J=judgment; C=correct, W=usable but wrong, U=unscored/unusable.',
                 'RC/JW and RW/JC below are counts / ALL inputs; U remains separate.',
                 'Primary joint tables use frozen E1 semantic mapping; strict tables are also saved.']
        for sp in SPLITS:
            lines.append('--- ' + sp + ' ---')
            for s in SEEDS:
                a = report['results'][s][sp]['semantic']
                m, c = a['metrics'], a['matrix']
                lines.append(f"seed{s}: EM={m['StrictEM']['percent']:.2f} V={m['validity']['percent']:.2f} "
                             f"R={m['records']['percent']:.2f} RC/JW={c['CW']}/{a['count']} "
                             f"RW/JC={c['WC']}/{a['count']} RC/JU={c['CU']} RU/JC={c['UC']}")
            a = report['five_run_summary'][sp]['semantic']['records_correct_judgment_wrong']
            ci = report['protocol_bootstrap'][sp]['fixed_checkpoint_mean']['records_correct_judgment_wrong']
            lines.append(f"RC/JW fixed-run mean={a['mean_percent']:.4f}%; across-run sample SD={a['sample_sd_percentage_points']:.4f}pp; "
                         f"exploratory protocol 95% CI=[{ci[0]:.4f}, {ci[1]:.4f}]%")
        lines += ['Length is nested in Family: never add counts.',
                  'C,C is not necessarily StrictEM. No joint-error finding proves an internal causal mechanism.',
                  'Five checkpoints are fixed runs, not five independent test sets; training independence not proven.',
                  '95% intervals are exploratory; not E2 confirmatory intervals. [0,0] is not a population guarantee.',
                  'Saved: ' + str(out / 'report.json')]
        (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        files = sorted(p for p in out.iterdir() if p.is_file())
        (out / 'sha256sums.txt').write_text(''.join(sha256(p) + '  ' + p.name + '\n' for p in files), encoding='utf-8')
        print('\n' + '\n'.join(lines), flush=True)
        return out
    except Exception as exc:
        report['status'] = 'FAILED_DO_NOT_USE_PARTIAL_RESULTS'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        report['traceback'] = traceback.format_exc()
        write_json(out / 'error.json', report)
        print('STOP:', report['error'], '\nDetails:', out / 'error.json', flush=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory', type=Path)
    ap.add_argument('--scorer', type=Path, default=Path('/root/autodl-tmp/A5_E0_2b_score_audit.py'))
    ap.add_argument('--semantic-helper', type=Path, default=Path('/root/autodl-tmp/A5_E1_run_pilot_v2.py'))
    ap.add_argument('--bootstrap-reps', type=int, default=20000)
    ap.add_argument('--bootstrap-seed', type=int, default=2026111801)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    require(args.bootstrap_reps >= 1000, 'At least 1000 bootstrap replicates required')
    import numpy as np
    scorer, strict_info = load_frozen(args.scorer, STRICT_HASH, 's1_frozen_strict')
    semantic_helper, semantic_info = load_frozen(args.semantic_helper, SEMANTIC_HASH, 's1_frozen_semantic')
    baseline_tests = scorer.self_test()
    require(baseline_tests['passed'] == baseline_tests['total'] == 13, 'Frozen scorer self-tests failed')
    tests = self_test(scorer, semantic_helper, np)
    print(f"Frozen scorer self-tests: 13/13 PASS; joint-analysis self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)", flush=True)
    if args.self_test:
        return
    require(args.inventory is not None, '--inventory is required')
    started = time.monotonic()
    execute(args, scorer, semantic_helper, tests, {'strict': strict_info, 'semantic': semantic_info}, np)
    print(f'Elapsed CPU analysis wall time: {time.monotonic()-started:.1f} seconds', flush=True)


if __name__ == '__main__':
    main()
