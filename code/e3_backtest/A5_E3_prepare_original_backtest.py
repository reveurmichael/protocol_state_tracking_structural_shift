"""Prepare a CPU-only, exploratory original-task backtest. Never starts inference.

Uses the completed E2 configuration only as a frozen identity reference.
All new outputs are written to a new e3_original_prepare_* directory.
Reference assistant answers are excluded from inputs.jsonl by construction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
from importlib import metadata
import json
from pathlib import Path
import re
import sys
import tempfile
import traceback

PLAN_HASH = '01c054c93282d32ebc6742a5bcc55e3a42b35faff7643bcc7df721b65d164aa8'
CONFIG_HASH = '67aa7b54a6a6f72d1d3b9b63460c2e6d8e40cfe30ddc20c6d3eb43cb6a47509a'
ANALYSIS_SHA = '70a67cd461543400c98169f9a24b5257e46417dca613c8bd3b4687990ba28d30'
SCORER_SHA = 'd162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060'
EVALUATOR_SHA = '21d01097050c3cb61279bde33984fccd2abff28b4a1ac5b7cfc29f90aa035575'
SPLITS = ('test_id', 'test_family_ood', 'test_length_ood')
EXPECTED_COUNTS = {'test_id': 360, 'test_family_ood': 1200, 'test_length_ood': 220}
EXPECTED_PROTOCOLS = {'test_id': 30, 'test_family_ood': 100, 'test_length_ood': 52}
DEFAULT_ROOT = Path('/root/autodl-tmp/protocol-state-tracking')
RUN_NAME = 'e2_data_m9m8eh8f_baseline_v1_coarse_v1_fine_v1_projections_v1_confirm_plan_v1_run_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(obj):
    return hashlib.sha256(stable(obj).encode('utf-8')).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, f'Duplicate JSON key: {k}')
            out[k] = v
        return out
    def bad_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=bad_constant)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(stable(row) + '\n')


def bound_file(path, expected=None):
    path = Path(path)
    require(path.is_file(), 'Missing file: ' + str(path))
    value = sha256(path)
    require(expected is None or value == expected, 'File identity differs: ' + str(path))
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': value}


def scorer_module(path):
    bound_file(path, SCORER_SHA)
    spec = importlib.util.spec_from_file_location('e3_frozen_strict_scorer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tests = module.self_test()
    require(tests['passed'] == tests['total'] == 13, 'Frozen scorer self-tests failed')
    return module


def reference_execution(row, gold):
    """Replay the actual rendered rules, including loops and first-event failure."""
    msgs = row.get('messages')
    require(isinstance(msgs, list) and [m.get('role') for m in msgs] == ['system', 'user', 'assistant'],
            'Unexpected message roles: ' + str(row.get('trace_id')))
    require(all(isinstance(m.get('content'), str) for m in msgs), 'Nontext message')
    text = msgs[1]['content']
    require(text.count('PROTOCOL:\n') == 1 and text.startswith('PROTOCOL:\n'), 'Unexpected protocol header')
    require(text.count('\n\nTRACE:\n') == 1 and text.count('\n\nTASK:\n') == 1, 'Ambiguous trace delimiters')
    protocol_text, rest = text[len('PROTOCOL:\n'):].split('\n\nTRACE:\n')
    trace_text, task_text = rest.split('\n\nTASK:\n')
    require(task_text == 'Determine the protocol state trajectory and validity. Return only the requested JSON object.',
            'Task instruction differs from the historical evaluator input')
    fields, transitions = {}, {}
    in_transitions = False
    for line in protocol_text.splitlines():
        if line == 'transitions:':
            require(not in_transitions, 'Duplicate transitions section'); in_transitions = True
        elif in_transitions:
            m = re.fullmatch(r'  (\S+) \+ (\S+) -> (\S+)', line)
            require(m is not None, 'Unrecognized transition: ' + line)
            source, event, target = m.groups()
            require((source, event) not in transitions, 'Duplicate deterministic rule')
            transitions[source, event] = target
        else:
            require(': ' in line, 'Unrecognized protocol field')
            key, value = line.split(': ', 1)
            require(key not in fields, 'Duplicate protocol field'); fields[key] = value
    require(set(fields) == {'protocol_id', 'states', 'initial_state', 'terminal_states', 'events'} and transitions,
            'Incomplete rendered protocol')
    require(fields['protocol_id'] == row.get('protocol_id'), 'Rendered protocol identity mismatch')
    states, events = fields['states'].split(', '), fields['events'].split(', ')
    require(len(states) == len(set(states)) and len(events) == len(set(events)), 'Repeated state or event declaration')
    require(fields['initial_state'] in states, 'Initial state undeclared')
    require(all(s in states for s in fields['terminal_states'].split(', ')), 'Terminal state undeclared')
    require(all(s in states and t in states and e in events for (s, e), t in transitions.items()), 'Rule has undeclared symbols')
    lines = trace_text.splitlines()
    require(len(lines) >= 3 and lines[0] == 'initial_state: ' + fields['initial_state'] and lines[1] == 'events:',
            'Trace header differs from rendered initial state')
    trace = []
    for i, line in enumerate(lines[2:], 1):
        m = re.fullmatch(r'  (\d+)\. (\S+)', line)
        require(m is not None and int(m[1]) == i, 'Nonconsecutive trace steps')
        trace.append(m[2])
    current, changes, first_invalid = fields['initial_state'], [], None
    for i, event in enumerate(trace, 1):
        target = transitions.get((current, event))
        if target is None:
            first_invalid = i; break
        changes.append({'step': i, 'from': current, 'to': target})
        current = target
    reconstructed = {'is_valid': first_invalid is None, 'state_changes': changes, 'first_invalid_step': first_invalid}
    require(stable(reconstructed) == stable(gold), 'Rendered-rule replay disagrees with reference: ' + row['trace_id'])
    return {'events': trace, 'trace_length': len(trace), 'rendered_protocol_sha256': hashlib.sha256(protocol_text.encode()).hexdigest(),
            'contains_ACK': 'ACK' in trace,
            'gold_prefix_self_loops': sum(x['from'] == x['to'] for x in changes),
            'gold_valid_ends_in_terminal': (current in fields['terminal_states'].split(', ')) if gold['is_valid'] else None}


def certify_dataset(path, scorer, expected_count, expected_protocols):
    rows, golds, pairs = scorer.load_reference(path)
    require(len(rows) == expected_count, f'Count differs: {path} has {len(rows)} rows')
    require(sum(g['is_valid'] for g in golds.values()) == expected_count // 2, 'Unbalanced reference labels')
    require(all(isinstance(r.get('protocol_id'), str) and r['protocol_id'] for r in rows.values()), 'Missing protocol identity')
    require(len({r['protocol_id'] for r in rows.values()}) == expected_protocols, 'Protocol count differs')
    info = {tid: reference_execution(row, golds[tid]) for tid, row in rows.items()}
    rule_ids = defaultdict(set)
    for tid, row in rows.items(): rule_ids[row['protocol_id']].add(info[tid]['rendered_protocol_sha256'])
    require(all(len(v) == 1 for v in rule_ids.values()), 'One protocol ID maps to different rule tables')
    pair_for = {tid: pid for pid, tids in pairs.items() for tid in tids}
    return {'rows': rows, 'golds': golds, 'pairs': pairs, 'info': info, 'pair_for': pair_for}


def certify_nested(family, length):
    require(set(length['rows']) <= set(family['rows']), 'Length contains non-Family trace IDs')
    for tid, r in length['rows'].items():
        require(stable(r) == stable(family['rows'][tid]), 'Length row differs from Family: ' + tid)
        require(length['pair_for'][tid] == family['pair_for'][tid], 'Length pair identity differs')
    for tids in length['pairs'].values():
        require(set(family['pairs'][family['pair_for'][tids[0]]]) == set(tids), 'Length cuts an incomplete pair')


def select_smoke(refs):
    selected, used_protocols = [], set()
    length_ids = set(refs['test_length_ood']['rows'])
    for split, stratum, number in [('test_id', 'id', 3), ('test_family_ood', 'length', 1), ('test_family_ood', 'nonlength', 2)]:
        d = refs[split]
        candidates = []
        for pid, tids in d['pairs'].items():
            if stratum == 'length' and not all(t in length_ids for t in tids): continue
            if stratum == 'nonlength' and any(t in length_ids for t in tids): continue
            candidates.append(pid)
        candidates.sort(key=lambda p: hashlib.sha256(('E3_smoke_v1|' + split + '|' + p).encode()).hexdigest())
        chosen = 0
        for pid in candidates:
            tids = d['pairs'][pid]; protocol = d['rows'][tids[0]]['protocol_id']
            if protocol in used_protocols: continue
            used_protocols.add(protocol)
            for tid in sorted(tids): selected.append({'split': split, 'stratum': stratum, 'trace_id': tid, 'pair_id': pid, 'protocol_id': protocol})
            chosen += 1
            if chosen == number: break
        require(chosen == number, 'Insufficient distinct protocols for smoke stratum ' + stratum)
    require(len(selected) == 12, 'Expected 12 engineering inputs')
    return selected


def verify_historical(folder, split, ref, scorer, out):
    path = folder / f'{split}_predictions.jsonl'
    report = scorer.audit_file(path, (ref['rows'], ref['golds'], ref['pairs']), out)
    require(report['status'] == 'COMPLETE' and report['missing_raw_prediction_count'] == 0, 'Incomplete historical raw outputs')
    return report


def prepare(args):
    root = args.root.resolve()
    require(root.is_dir(), 'Project directory missing: ' + str(root))
    e2 = args.e2_run or root / 'outputs/a5_mechanistic' / RUN_NAME
    cfg = read_json(e2/'run_config.json')
    require(cfg.get('config_hash') == CONFIG_HASH and digest(cfg['configuration']) == CONFIG_HASH, 'E2 config identity mismatch')
    config = cfg['configuration']; runtime = config['runtime']
    require(config['plan_hash'] == PLAN_HASH, 'Unexpected E2 plan')
    bound_file(e2/'analysis.json', ANALYSIS_SHA)
    receipt = read_json(e2/'implementation_receipt.json')
    require(receipt['plan_hash'] == PLAN_HASH and receipt['config_hash'] == CONFIG_HASH, 'Implementation receipt differs')
    parent = args.output_parent or root/'outputs/a5_mechanistic'
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='e3_original_prepare_', dir=parent))
    print('Output directory:', out, flush=True)
    try:
        helper_dir = args.helper_dir or Path(__file__).resolve().parent
        print('Checking frozen implementation and environment identities ...', flush=True)
        files = {'e2_config': bound_file(e2/'run_config.json'), 'e2_analysis': bound_file(e2/'analysis.json', ANALYSIS_SHA),
                 'e2_receipt': bound_file(e2/'implementation_receipt.json'), 'this_script': bound_file(__file__)}
        for name, expected in runtime['helper_hashes'].items():
            require(Path(name).name == name, 'Unexpected helper path')
            files['helper/' + name] = bound_file(helper_dir/name, expected)
        files['historical_evaluator'] = bound_file(root/'scripts/evaluate_qwen3_qlora.py', EVALUATOR_SHA)
        scorer = scorer_module(helper_dir/'A5_E0_2b_score_audit.py')
        versions = {}
        for name, expected in runtime['packages'].items():
            versions[name] = metadata.version(name)
            require(versions[name] == expected, f'Package version differs: {name} expected {expected}, found {versions[name]}')
        model = Path(runtime['model_path'])
        for name, expected in runtime['small_model_files'].items(): files['model/' + name] = bound_file(model/name, expected)
        base = {}
        for i, (name, item) in enumerate(runtime['base_weights'].items(), 1):
            path = model/name
            require(path.is_file() and path.stat().st_size == item['bytes'], 'Base shard missing or size changed: ' + name)
            if args.hash_base:
                print(f'Checking base content {i}/5: {name}', flush=True)
                base[name] = bound_file(path, item['sha256'])
            else: base[name] = {'path': str(path), 'bytes': path.stat().st_size, 'content_hash_verified_this_run': False}
        for seed in ['seed44', 'seed46']:
            identity = runtime['adapters'][seed]; path = root/'outputs'/f'qwen3_compact_{seed}'
            files[seed+'/weights'] = bound_file(path/'adapter_model.safetensors', identity['weight_sha256'])
            files[seed+'/config'] = bound_file(path/'adapter_config.json', identity['config_sha256'])
        data = root/'datasets/protocol_state_tracking_v1/chat/compact_delta'
        print('Checking full references and replaying actual rendered rules ...', flush=True)
        refs, summaries = {}, {}
        for split in SPLITS:
            path = data/f'{split}.jsonl'; files['data/'+split] = bound_file(path)
            d = refs[split] = certify_dataset(path, scorer, EXPECTED_COUNTS[split], EXPECTED_PROTOCOLS[split])
            summaries[split] = {'count': len(d['rows']), 'protocols': len({r['protocol_id'] for r in d['rows'].values()}),
                                'pairs': len(d['pairs']), 'valid': sum(g['is_valid'] for g in d['golds'].values())}
            print(split + ': ' + stable(summaries[split]), flush=True)
        certify_nested(refs['test_family_ood'], refs['test_length_ood'])
        id_protocols = {r['protocol_id'] for r in refs['test_id']['rows'].values()}
        family_protocols = {r['protocol_id'] for r in refs['test_family_ood']['rows'].values()}
        require(not (id_protocols & family_protocols), 'ID and Family share protocol identifiers')
        require(not (set(refs['test_id']['rows']) & set(refs['test_family_ood']['rows'])), 'ID and Family share trace identifiers')
        print('Length nesting: identical full rows and complete pairs; PASS', flush=True)
        history = {}
        for seed, tag in [('seed44', '20261027_v1'), ('seed46', '20261028_v1')]:
            folder = root/'outputs'/f'qwen3_compact_{seed}_maxnew256_full_{tag}'
            oldrun = read_json(folder/'run.json')
            expected_run = {'model_path': str(model), 'adapter_path': str(root/'outputs'/f'qwen3_compact_{seed}'),
                            'data_root': str(data), 'supervision': 'compact_delta', 'max_length': 1024,
                            'max_new_tokens': 256, 'do_sample': False}
            for k, v in expected_run.items(): require(stable(oldrun.get(k)) == stable(v), f'Historical run parameter differs: {seed}/{k}')
            require(set(SPLITS) <= set(oldrun.get('splits', [])), 'Historical run lacks a required split')
            files[seed+'/historical_run'] = bound_file(folder/'run.json')
            for split in SPLITS:
                report = verify_historical(folder, split, refs[split], scorer, out/f'{seed}_{split}_historical_audit.jsonl')
                history[seed+'/'+split] = report
                files[seed+'/historical_'+split] = bound_file(folder/f'{split}_predictions.jsonl', report['prediction_sha256'])
                print(f'Historical {seed}/{split}: {report["prediction_rows"]}/{EXPECTED_COUNTS[split]} raw outputs; PASS', flush=True)
        # Model inputs contain no assistant answer or derived reference fields.
        inputs, labels = [], []
        for split in SPLITS[:2]:
            d = refs[split]
            for tid, row in d['rows'].items():
                model_input = {'split': split, 'trace_id': tid, 'protocol_id': row['protocol_id'],
                               'pair_id': d['pair_for'][tid], 'messages': row['messages'][:-1],
                               'messages_sha256': digest(row['messages'][:-1])}
                inputs.append(model_input)
                labels.append({'split': split, 'trace_id': tid, 'protocol_id': row['protocol_id'], 'pair_id': d['pair_for'][tid],
                               'label': d['golds'][tid], **d['info'][tid]})
        write_jsonl(out/'inputs.jsonl', inputs)
        write_jsonl(out/'references.jsonl', labels)
        write_json(out/'length_slice_ids.json', sorted(refs['test_length_ood']['rows']))
        smoke = select_smoke(refs); write_json(out/'smoke_ids.json', smoke)
        plan = {
            'stage': 'E3_original_task_exploratory_backtest', 'version': 1,
            'scope': 'Known historical test sets; exploratory transfer audit, not independent E2 confirmation or causal error attribution.',
            'e2_plan_hash': PLAN_HASH, 'e2_config_hash': CONFIG_HASH,
            'models': ['seed44', 'seed46'], 'splits_to_generate': list(SPLITS[:2]),
            'conditions': [{'name': 'clean', 'scale_factor': 1.0}, {'name': 'target_off', 'scale_factor': 0.0}],
            'intervention': {'layer_zero_based': 18, 'projection': 'o_proj', 'object': 'LoRA update only',
                             'positions': 'All input and cached generation positions', 'base_projection_retained': True},
            'native_generation': {'max_length': 1024, 'max_new_tokens': 256, 'do_sample': False, 'enable_thinking': False,
                                  'add_generation_prompt': True, 'tokenizer_call_add_special_tokens': 'Historical default retained',
                                  'pad_token_id': 'tokenizer.eos_token_id as in historical evaluator',
                                  'truncation': 'Forbidden; fail preflight if historical input would exceed budget'},
            'clean_policy': 'Generate clean and target_off anew; historical raw outputs are comparison references only.',
            'count': {'inputs_per_model_condition': 1560, 'model_condition_jobs': 4, 'split_jobs': 8,
                      'native_outputs': 6240, 'length_slice': 220, 'additional_length_inference': 0,
                      'engineering_smoke_inputs': 12, 'engineering_outputs_excluded_from_main_count': True},
            'metrics': ['StrictEM', 'SemV', 'SemR', 'FR', 'FA', 'unscored_validity', 'unusable_records',
                        'correct_records_wrong_judgment', 'correct_records_unscored_judgment',
                        'first_invalid_step_accuracy_on_invalid', 'pair_complete_accuracy',
                        'correct_to_wrong', 'wrong_to_correct', 'unscored_to_correct', 'correct_to_unscored'],
            'metric_policy': {'strict': 'Frozen E0.2b scorer', 'semantic': 'Frozen E1 compatibility mapping; no gold-based repair',
                              'denominator': 'All inputs; FR/FA use all gold-valid/all gold-invalid inputs respectively',
                              'comparison': 'target_off minus clean', 'D_and_Q4': 'Not defined on these non-quartet inputs'},
            'statistics': {'unit': 'protocol_id within each split; retain all its paired traces and both conditions',
                           'intervals': 'Exploratory paired protocol 95% percentile bootstrap', 'replicates': 20000,
                           'seed': 2026111203, 'multiple_comparisons': 'No confirmatory significance claims'},
            'descriptive_slices': ['nested Length', 'gold-valid contains ACK', 'gold-valid self-loop count', 'trace length'],
            'case_policy': 'Known ACK/rejection cases are retrospective examples; not outcome-selected overall denominators.',
            'runtime_identity_from_E2': runtime,
            'ready_to_start_full_inference': False,
            'preflight_required': ['Fresh tokenization and actual prompt/token hashes for all inputs',
                                   'Base shard content hashes if not checked at preparation',
                                   '12 fixed inputs for both checkpoints; repeat/noop and target scale/restore checks',
                                   'Clean historical replay comparison; report rather than silently accept any drift',
                                   'Same-checkpoint layer/module identity and effective scaling verification',
                                   'Bind runner and analyzer implementation hashes before full inference'],
        }
        inputs_bound = {n: bound_file(out/n) for n in ['inputs.jsonl', 'references.jsonl', 'length_slice_ids.json', 'smoke_ids.json']}
        for item in files.values():
            require(sha256(item['path']) == item['sha256'], 'Source file changed during preparation: ' + item['path'])
        plan['prepared_files'] = inputs_bound
        plan['source_files'] = files
        plan['base_shards'] = base
        plan['base_content_verified_this_run'] = args.hash_base
        plan['packages'] = versions
        write_json(out/'plan.json', {'plan': plan, 'plan_hash': digest(plan)})
        report = {'status': 'READY_FOR_RUNTIME_PREFLIGHT', 'references': summaries, 'history': history,
                  'source_files': files, 'base_content_verified_this_run': args.hash_base,
                  'historical_exact_prompt_identity_proven': False,
                  'historical_identity_note': 'Matching current labels/IDs and run parameters does not prove historical prompts were identical.',
                  'independent_rendered_rule_replay': 'PASS', 'project_interpreter_crosscheck_this_stage': False,
                  'length_full_row_nesting': 'PASS', 'tokenizer_and_gpu_preflight': 'NOT_RUN',
                  'new_model_outputs': 0, 'training': 'NOT_RUN', 'plan_hash': digest(plan)}
        write_json(out/'report.json', report)
        summary = '\n'.join(['=== E3 ORIGINAL-TASK PREPARATION ===', 'status: READY_FOR_RUNTIME_PREFLIGHT',
                              'Reference replay: 360 ID / 1200 Family / 220 nested Length; PASS',
                              'Unique protocol counts: ID=30 Family=100 Length slice=52',
                              'Historical raw files: 6/6, complete coverage and matching labels',
                              'Model/implementation identities: PASS',
                              'Base content hashing: ' + ('5/5 PASS' if args.hash_base else 'PENDING; not verified this run'),
                              'Smoke: 12 fixed inputs from 6 complete pairs, selected without model outcomes',
                              'Full plan: 2 models x 2 conditions x 1560 inputs = 6240 outputs',
                              'Length: derive from Family; no separate generation',
                              'D/Q4: not applicable to original non-quartet inputs',
                              'Tokenizer / inference / intervention checks: NOT RUN',
                              'Full inference must wait for a bound runner and successful runtime preflight.',
                              'Plan: ' + str(out/'plan.json'), 'Report: ' + str(out/'report.json')])
        (out/'summary.txt').write_text(summary+'\n', encoding='utf-8')
        print(summary, flush=True)
        return out
    except Exception as exc:
        write_json(out/'error.json', {'status': 'STOPPED_BEFORE_INFERENCE', 'error': f'{type(exc).__name__}: {exc}',
                                     'traceback': traceback.format_exc()})
        print('Preparation stopped; inspect ' + str(out/'error.json'), flush=True)
        raise


def self_test():
    import copy
    tests = []
    gold = {'is_valid': True, 'state_changes': [{'step': 1, 'from': 'S0', 'to': 'S0'}, {'step': 2, 'from': 'S0', 'to': 'S1'}], 'first_invalid_step': None}
    row = {'trace_id': 'p_valid', 'protocol_id': 'p', 'messages': [
        {'role': 'system', 'content': 'JSON only'},
        {'role': 'user', 'content': 'PROTOCOL:\nprotocol_id: p\nstates: S0, S1\ninitial_state: S0\nterminal_states: S1\nevents: RETRY, ACK\ntransitions:\n  S0 + RETRY -> S0\n  S0 + ACK -> S1\n\nTRACE:\ninitial_state: S0\nevents:\n  1. RETRY\n  2. ACK\n\nTASK:\nDetermine the protocol state trajectory and validity. Return only the requested JSON object.'},
        {'role': 'assistant', 'content': json.dumps(gold)}]}
    def check(name, cond): require(cond, name); tests.append(name)
    def rejects(name, function):
        try: function()
        except (ValueError, KeyError, TypeError): tests.append(name); return
        raise AssertionError('Mutation accepted: ' + name)
    info = reference_execution(row, gold)
    check('self_loop_recorded', info['gold_prefix_self_loops'] == 1)
    short = copy.deepcopy(row); short['messages'][1]['content'] = short['messages'][1]['content'].replace('  2. ACK\n\nTASK:', '\nTASK:')
    shortgold = {'is_valid': True, 'state_changes': gold['state_changes'][:1], 'first_invalid_step': None}
    check('nonterminal_valid_prefix', reference_execution(short, shortgold)['gold_valid_ends_in_terminal'] is False)
    bad = copy.deepcopy(row); bad['messages'][1]['content'] = bad['messages'][1]['content'].replace('1. RETRY', '1. BAD')
    invalid = {'is_valid': False, 'state_changes': [], 'first_invalid_step': 1}
    check('invalid_first_event_empty_records', reference_execution(bad, invalid)['trace_length'] == 2)
    rejects('boolean_integer_distinction', lambda: reference_execution(row, {**gold, 'is_valid': 1}))
    bad = copy.deepcopy(row); bad['messages'][1]['content'] = bad['messages'][1]['content'].replace('  S0 + ACK -> S1', '  S0 + ACK -> S1\n  S0 + ACK -> S0')
    rejects('duplicate_rule', lambda: reference_execution(bad, gold))
    bad = copy.deepcopy(row); bad['messages'][1]['content'] = bad['messages'][1]['content'].replace('2. ACK', '3. ACK')
    rejects('nonconsecutive_events', lambda: reference_execution(bad, gold))
    bad = copy.deepcopy(row); bad['protocol_id'] = 'other'
    rejects('rendered_identity_mismatch', lambda: reference_execution(bad, gold))
    family = {'rows': {'p_valid': row}, 'pair_for': {'p_valid': 'p'}, 'pairs': {'p': ['p_valid']}}
    nested = copy.deepcopy(family); certify_nested(family, nested); tests.append('full_row_nesting')
    nested['rows']['p_valid']['messages'][0]['content'] = 'different'
    rejects('nested_same_ids_changed_prompt', lambda: certify_nested(family, nested))
    check('stable_object_identity', digest({'a': 1, 'b': 2}) == digest({'b': 2, 'a': 1}))
    print(f'E3 self-tests: {len(tests)}/{len(tests)} PASS (constructed cases only)', flush=True)
    return tests


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--e2-run', type=Path)
    parser.add_argument('--helper-dir', type=Path)
    parser.add_argument('--output-parent', type=Path)
    parser.add_argument('--hash-base', action='store_true', help='Read and hash all five base shards, without loading the model')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if not args.self_test: prepare(args)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
