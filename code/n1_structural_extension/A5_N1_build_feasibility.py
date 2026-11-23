"""N1.2 CPU-only STRUCTURAL-EXTENSION FEASIBILITY, not a frozen test set.
Uses no model weights, GPU, predictions, or outcome-based selection.
Original release exclusions are checked; E1/E2/guarded exclusions remain pending.
All outputs go into a fresh directory. Never edits original data or plans.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback

VERSION = 'n1_2_feasibility_v1'
SEED = 2026111802
EVENTS = ('OPEN', 'ACK', 'RETRY', 'STEP_1', 'STEP_2', 'STEP_3', 'STEP_4', 'STEP_5')
LENGTHS = (4, 8)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def info(path):
    p = Path(path).resolve()
    need(p.is_file(), 'Missing file: ' + str(p))
    return {'path': str(p), 'exists': True, 'bytes': p.stat().st_size, 'sha256': sha(p)}


def loads(text):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            need(k not in out, 'Duplicate JSON key: ' + k)
            out[k] = v
        return out
    def bad(value):
        raise ValueError('Nonfinite JSON: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad)


def read_json(path):
    return loads(Path(path).read_text(encoding='utf-8-sig'))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [loads(line) for line in f if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_rows(path, values):
    with Path(path).open('w', encoding='utf-8') as f:
        for value in values:
            f.write(stable(value) + '\n')


def rules_of(p):
    states, events, terminal = p['states'], p['events'], p['terminal_states']
    need(states and events and len(states) == len(set(states)) and len(events) == len(set(events)), 'Invalid symbols')
    need(all(isinstance(x, str) and x for x in states + events + terminal), 'Nontext symbol')
    need(p['initial_state'] in states and set(terminal) <= set(states), 'Invalid state markers')
    need(len(terminal) == len(set(terminal)), 'Repeated terminal')
    rules = {}
    for t in p['transitions']:
        s, e, z = t['source'], t['event'], t['target']
        need(s in states and z in states and e in events, 'Undeclared rule symbol')
        need((s, e) not in rules, 'Duplicate/nondeterministic rule')
        rules[s, e] = z
    need(rules, 'Empty rules')
    return rules


def graph_signature(p):
    """Conservative nonisomorphism certificate, NOT an exact isomorphism test.
    Erase event names, retain directed edges WITH multiplicity and root/terminal
    colors, then n+1 rounds of deterministic color refinement. Unequal signatures
    certify nonisomorphism (subject to SHA256); equal signatures are rejected
    conservatively and NEVER claimed to prove isomorphism.
    """
    rules = rules_of(p)
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for (s, _), z in rules.items():
        outgoing[s].append(z)
        incoming[z].append(s)
    colors = {s: digest([s == p['initial_state'], s in p['terminal_states']]) for s in p['states']}
    for _ in range(len(p['states']) + 1):
        colors = {s: digest([colors[s], sorted(colors[z] for z in outgoing[s]),
                            sorted(colors[z] for z in incoming[s])]) for s in p['states']}
    return digest([len(p['states']), len(rules), sorted(colors.values())])


def independent_reference(p, events):
    need(isinstance(events, list) and events, 'Empty/nonlist event sequence')
    rules, current, records = rules_of(p), p['initial_state'], []
    for k, event in enumerate(events, 1):
        if (current, event) not in rules:
            return {'is_valid': False, 'state_changes': records, 'first_invalid_step': k}
        nxt = rules[current, event]
        records.append({'step': k, 'from': current, 'to': nxt})
        current = nxt
    return {'is_valid': True, 'state_changes': records, 'first_invalid_step': None}


def candidate_protocol(attempt):
    """Eight reachable states, eleven edges, one absorbing terminal.
    Chain (7) + early branch + self-loop + backward edge + one extra edge.
    All eight event words come from the original retry vocabulary; assignments
    vary, so this is NOT an isolated topology-only manipulation.
    """
    rng = random.Random(SEED + attempt * 1009)
    chain = {(i, i + 1) for i in range(7)}
    branch_source = rng.choice((0, 1))
    branch = (branch_source, rng.randrange(branch_source + 2, 6))
    loop_node = rng.randrange(1, 6)
    backward_source = rng.randrange(3, 7)
    extra = {branch, (loop_node, loop_node), (backward_source, rng.randrange(backward_source))}
    edges = chain | extra
    options = [(s, z) for s in range(7) for z in range(8)
               if (s, z) not in edges and sum(a == s for a, _ in edges) < 3]
    additional = rng.choice(options)
    extra.add(additional)
    edge_list = sorted(chain | extra)
    need(len(edge_list) == 11, 'Graph construction edge count')
    # Require a globally used vocabulary and unique outgoing event at each state.
    for _ in range(1000):
        assigned = list(EVENTS) + [rng.choice(EVENTS) for _ in range(3)]
        rng.shuffle(assigned)
        keys = [(s, e) for (s, _), e in zip(edge_list, assigned)]
        if len(keys) == len(set(keys)):
            break
    else:
        raise ValueError('Event assignment capacity exhausted')
    interior = list(range(1, 7))
    rng.shuffle(interior)
    names = {0: 'S0', 7: 'S7', **{i: 'S' + str(j) for i, j in zip(range(1, 7), interior)}}
    transitions = [{'source': names[s], 'event': e, 'target': names[z]}
                   for (s, z), e in zip(edge_list, assigned)]
    extra_keys = {(names[s], e, names[z]) for (s, z), e in zip(edge_list, assigned) if (s, z) in extra}
    rng.shuffle(transitions)
    p = {'protocol_id': f'n1probe_{attempt:06d}', 'family_id': 'expanded_branch_return',
         'states': ['S' + str(i) for i in range(8)], 'initial_state': 'S0', 'terminal_states': ['S7'],
         'events': list(EVENTS), 'transitions': transitions,
         'motifs': ['expanded_branch_return'], 'generator_seed': SEED + attempt * 1009}
    rules_of(p)
    return p, extra_keys


def paths_at_length(p, length):
    rules = rules_of(p)
    by_state = defaultdict(list)
    for (s, e), z in sorted(rules.items()):
        by_state[s].append((e, z))
    paths = []
    def walk(current, events, edges, states):
        if len(events) == length:
            paths.append({'events': tuple(events), 'edges': tuple(edges), 'states': tuple(states)})
            return
        for e, z in by_state[current]:
            walk(z, events + [e], edges + [(current, e, z)], states + [z])
    walk(p['initial_state'], [], [], [p['initial_state']])
    # Independently count paths by forward dynamic programming.
    counts = {p['initial_state']: 1}
    for _ in range(length):
        nxt = defaultdict(int)
        for (s, _), z in rules.items():
            nxt[z] += counts.get(s, 0)
        counts = nxt
    need(len(paths) == sum(counts.values()), 'DFS/DP path-count mismatch')
    need(len({x['events'] for x in paths}) == len(paths), 'Repeated valid event sequence')
    return paths


def mutation(p, valid, k, rng, used):
    before = valid['states'][k - 1]
    rules = rules_of(p)
    options = [e for e in p['events'] if (before, e) not in rules
               and any(ev == e for _, ev in rules)]
    rng.shuffle(options)
    for event in options:
        invalid = list(valid['events'])
        invalid[k - 1] = event
        if tuple(invalid) not in used:
            return invalid
    return None


def validate_pair(p, valid, invalid, k):
    need(len(valid) == len(invalid), 'Pair length mismatch')
    need([i + 1 for i, (a, b) in enumerate(zip(valid, invalid)) if a != b] == [k], 'Pair must change exactly planned event')
    need(all(e in p['events'] for e in invalid), 'Mutation uses undeclared event')
    a, b = independent_reference(p, valid), independent_reference(p, invalid)
    need(a['is_valid'] and not b['is_valid'] and b['first_invalid_step'] == k, 'Invalid pair labels/first step')
    need(b['state_changes'] == a['state_changes'][:k - 1], 'Invalid records are not exactly the legal prefix')
    need(any(t['event'] == invalid[k - 1] for t in p['transitions']), 'Mutation event globally absent')
    return a, b


def select_pairs(p, extra_keys, group_index):
    rng = random.Random(SEED + p['generator_seed'] + 91)
    selected, capacity, used_valid, used_invalid = [], {}, set(), set()
    visited_edges, visited_states = set(), {p['initial_state']}
    for length in LENGTHS:
        paths = paths_at_length(p, length)
        eligible = [v for v in paths if set(v['edges']) & extra_keys]
        # Long paths must actually traverse a repeated state, not just decorative cycles.
        if length == 8:
            eligible = [v for v in eligible if len(set(v['states'])) < len(v['states'])]
        capacity[str(length)] = {'all_distinct_valid_paths': len(paths), 'eligible_paths_using_extension': len(eligible)}
        if len(eligible) < 2:
            return None
        rng.shuffle(eligible)
        positions = (1, length // 2, length)
        for pair_number in range(2):
            k = positions[(group_index + pair_number) % 3]
            # Deterministic outcome-free coverage heuristic; no model output is consulted.
            ordered = sorted(eligible, key=lambda v: (
                -len((set(v['edges']) & extra_keys) - visited_edges),
                -len(set(v['edges']) - visited_edges)))
            picked = None
            for path in ordered:
                if path['events'] in used_valid:
                    continue
                invalid = mutation(p, path, k, rng, used_invalid)
                if invalid is not None:
                    picked = (path, invalid)
                    break
            if picked is None:
                return None
            path, invalid = picked
            valid = list(path['events'])
            gold_valid, gold_invalid = validate_pair(p, valid, invalid, k)
            used_valid.add(tuple(valid)); used_invalid.add(tuple(invalid))
            visited_edges.update(path['edges']); visited_states.update(path['states'])
            selected.append({'length': length, 'pair_number': pair_number, 'invalid_step': k,
                             'valid_events': valid, 'invalid_events': invalid,
                             'valid_reference': gold_valid, 'invalid_reference': gold_invalid})
    need(len(used_valid) == 4 and len(used_invalid) == 4, 'Within-protocol duplicate inputs')
    covered_extras = len(extra_keys & visited_edges)
    if covered_extras < 2:
        return None
    return {'pairs': selected, 'capacity': capacity, 'coverage': {
        'states_visited_by_valid_paths': len(visited_states), 'states_total': len(p['states']),
        'edges_visited_by_valid_paths': len(visited_edges), 'edges_total': len(p['transitions']),
        'extension_edges_visited': covered_extras, 'extension_edges_total': len(extra_keys)}}


def renamed(p):
    q = copy.deepcopy(p)
    sm = {s: 'X' + str(i) for i, s in enumerate(reversed(p['states']))}
    em = {e: 'EV' + str(i) for i, e in enumerate(reversed(p['events']))}
    q['states'] = [sm[s] for s in reversed(p['states'])]
    q['events'] = [em[e] for e in reversed(p['events'])]
    q['initial_state'] = sm[p['initial_state']]
    q['terminal_states'] = [sm[s] for s in p['terminal_states']]
    q['transitions'] = [{'source': sm[t['source']], 'event': em[t['event']], 'target': sm[t['target']]}
                        for t in reversed(p['transitions'])]
    q['protocol_id'] = 'renamed_copy'; q['generator_seed'] += 1
    return q


def self_tests():
    cases = []
    def check(name, value):
        need(value, 'Self-test failed: ' + name); cases.append(name)
    def rejects(name, fn):
        try:
            fn()
        except ValueError:
            check(name, True)
        else:
            check(name, False)
    p, extra = candidate_protocol(0)
    check('deterministic_generator', stable(p) == stable(candidate_protocol(0)[0]))
    check('eight_states_eleven_edges', len(p['states']) == 8 and len(p['transitions']) == 11)
    check('all_vocabulary_used', {t['event'] for t in p['transitions']} == set(EVENTS))
    check('global_state_event_rename_invariance', graph_signature(p) == graph_signature(renamed(p)))
    q = copy.deepcopy(p); q['transitions'].reverse(); q['states'].reverse(); q['events'].reverse()
    check('order_invariance', graph_signature(p) == graph_signature(q))
    q = copy.deepcopy(p); q['terminal_states'] = ['S6']
    check('terminal_marker_retained', graph_signature(p) != graph_signature(q))
    q = copy.deepcopy(p); q['initial_state'] = 'S6'
    check('initial_marker_retained', graph_signature(p) != graph_signature(q))
    q = copy.deepcopy(p); q['transitions'].append(dict(q['transitions'][0]))
    rejects('nondeterminism_rejected', lambda: rules_of(q))
    q = copy.deepcopy(p); t = dict(q['transitions'][0]); t['event'] = 'EXTRA'; q['events'].append('EXTRA'); q['transitions'].append(t)
    check('edge_multiplicity_retained', graph_signature(p) != graph_signature(q))
    result = select_pairs(p, extra, 0)
    check('four_valid_invalid_pairs', result is not None and len(result['pairs']) == 4)
    check('extension_actually_traversed', result['coverage']['extension_edges_visited'] >= 2)
    for length in LENGTHS:
        ps = [x for x in result['pairs'] if x['length'] == length]
        check('actual_length_' + str(length), len(ps) == 2 and all(len(x['valid_events']) == len(x['invalid_events']) == length for x in ps))
        check('two_distinct_valid_paths_' + str(length), len({tuple(x['valid_events']) for x in ps}) == 2)
    pair = result['pairs'][0]
    check('first_invalid_empty_records', pair['invalid_step'] == 1 and pair['invalid_reference']['state_changes'] == [])
    check('suffix_retained_after_invalid', len(pair['invalid_events']) == 4 and pair['invalid_events'][1:] == pair['valid_events'][1:])
    bad = list(pair['valid_events']); bad[0] = 'UNDECLARED'
    rejects('unknown_event_mutation_rejected', lambda: validate_pair(p, pair['valid_events'], bad, 1))
    rejects('wrong_mutation_position_rejected', lambda: validate_pair(p, pair['valid_events'], pair['invalid_events'], 2))
    small = {'states': ['A', 'B'], 'initial_state': 'A', 'terminal_states': ['B'], 'events': ['x', 'y'],
             'transitions': [{'source': 'A', 'event': 'x', 'target': 'A'}, {'source': 'A', 'event': 'y', 'target': 'B'}]}
    check('self_loops_recorded', len(independent_reference(small, ['x', 'x'])['state_changes']) == 2)
    check('nonterminal_ending_valid', independent_reference(small, ['x'])['is_valid'])
    check('terminal_entry_legal', independent_reference(small, ['y'])['is_valid'])
    check('after_terminal_invalid', independent_reference(small, ['y', 'x'])['first_invalid_step'] == 2)
    rejects('duplicate_JSON_keys_rejected', lambda: loads('{"a":1,"a":2}'))
    # Exact brute-force vertex permutations of one tiny graph crosscheck the invariant.
    import itertools
    for order in itertools.permutations(range(3)):
        r = {'states': ['A', 'B', 'C'], 'initial_state': 'A', 'terminal_states': ['C'], 'events': ['x', 'y', 'z'],
             'transitions': [{'source': 'A', 'event': 'x', 'target': 'B'}, {'source': 'B', 'event': 'y', 'target': 'B'}, {'source': 'B', 'event': 'z', 'target': 'C'}]}
        q = copy.deepcopy(r); sm = {s: 'T' + str(i) for s, i in zip(r['states'], order)}
        q['states'] = [sm[s] for s in r['states']]; q['initial_state'] = sm['A']; q['terminal_states'] = [sm['C']]
        for t in q['transitions']:
            t['source'] = sm[t['source']]; t['target'] = sm[t['target']]
        need(graph_signature(q) == graph_signature(r), 'Small permutation crosscheck failed')
    check('all_six_small_state_permutations', True)
    return {'passed': len(cases), 'total': len(cases), 'cases': cases, 'scope': 'constructed only'}


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--overlap-report', type=Path)
    ap.add_argument('--output-parent', type=Path)
    ap.add_argument('--probe-groups', type=int, default=96, help='Capacity probe only; not frozen statistical sample size')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    tests = self_tests()
    print(f"N1.2 feasibility self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)", flush=True)
    if args.self_test:
        return
    need(args.overlap_report is not None, '--overlap-report is required')
    need(3 <= args.probe_groups <= 192 and args.probe_groups % 3 == 0, 'Probe groups must be a multiple of 3 from 3 to 192')
    started = time.monotonic()
    overlap = read_json(args.overlap_report)
    need(overlap.get('status') == 'OVERLAP_AUDIT_COMPLETE_DESIGN_REVIEW_REQUIRED', 'N1.1 not complete')
    bound = {}
    def bind(item):
        p = Path(item['path'])
        need(item.get('exists') and p.is_file() and sha(p) == item['sha256'], 'Bound source missing/changed: ' + str(p))
        bound[str(p.resolve())] = info(p)
        return p
    bind(info(args.overlap_report)); bind(info(__file__))
    for item in overlap['sources']:
        bind(item)
    inv = read_json(bind(overlap['inventory']))
    need(inv.get('status') == 'INVENTORY_COMPLETE_DESIGN_REVIEW_REQUIRED', 'N1.0 not complete')
    helper = load_helper('n1_inventory_for_feasibility', bind(inv['script']))
    overlap_helper = load_helper('n1_overlap_for_feasibility', bind(overlap['script']))
    root = Path(inv['root']).resolve()
    for name in ('models.py', 'interpreter.py', 'rendering.py', '__init__.py'):
        rel = 'src/protocol_state_tracking/' + name
        if rel in inv['files']:
            bind(inv['files'][rel])
        else:
            bind(info(root / rel))
    registry_path = bind(inv['files']['dataset/protocols.jsonl'])
    train_path = bind(inv['files']['chat/train'])
    registry = read_rows(registry_path)
    old_signatures = {graph_signature(p) for p in registry}
    train_rows = read_rows(train_path)
    systems = {row['messages'][0]['content'] for row in train_rows}
    need(len(systems) == 1, 'Original system prompt is not unique')
    system_prompt = next(iter(systems))
    all_old_events = {e for p in registry for e in p['events']}
    need(set(EVENTS) <= all_old_events, 'Candidate event vocabulary contains new words')
    src = str(root / 'src'); sys.path.insert(0, src); sys.dont_write_bytecode = True
    import protocol_state_tracking.models as models
    import protocol_state_tracking.interpreter as interpreter
    import protocol_state_tracking.rendering as rendering
    import protocol_state_tracking as package
    import pydantic
    for module, name in ((models, 'models.py'), (interpreter, 'interpreter.py'), (rendering, 'rendering.py'), (package, '__init__.py')):
        need(Path(module.__file__).resolve() == (root / 'src/protocol_state_tracking' / name).resolve(), 'Imported wrong project module')
    parent = args.output_parent or root / 'outputs/paper_supplement'
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='n1_feasibility_', dir=str(parent)))
    print('Report directory:', out, flush=True)
    report = {'stage': 'N1_2_structural_extension_feasibility', 'version': VERSION, 'status': 'RUNNING',
        'self_tests': tests, 'overlap_report': info(args.overlap_report), 'script': info(__file__),
        'python': sys.version, 'pydantic': pydantic.__version__, 'probe_target': args.probe_groups,
        'new_candidate_data_generated': True, 'frozen_confirmation_dataset': False,
        'model_inference_run': False, 'gpu_run': False, 'training_run': False, 'ready_for_inference': False,
        'tokenizer_checked': False, 'complete_prior_exclusion_checked': False, 'design_frozen': False,
        'old_data_modified': False, 'sample_size_power_or_precision_validated': False}
    try:
        protocols, rows, details = [], [], []
        signatures = set(); rejected = Counter(); task_keys = set(); prompt_keys = set()
        checks = 0; old_bytes = {item['path']: item['sha256'] for item in bound.values()}
        max_attempts = max(1000, args.probe_groups * 100)
        print('Generating candidate structures and exact-length pairs (CPU only) ...', flush=True)
        for attempt in range(max_attempts):
            p, extra = candidate_protocol(attempt)
            signature = graph_signature(p)
            if signature in old_signatures:
                rejected['original_release_signature_collision'] += 1; continue
            if signature in signatures:
                rejected['candidate_signature_collision_conservatively_rejected'] += 1; continue
            chosen = select_pairs(p, extra, len(protocols))
            if chosen is None:
                rejected['path_pair_or_coverage_capacity'] += 1; continue
            need(graph_signature(renamed(p)) == signature, 'Per-candidate rename-invariance failure')
            instance = models.Protocol.model_validate(p)
            runner = interpreter.ProtocolInterpreter(instance)
            group_rows = []
            for pair in chosen['pairs']:
                pair_id = f"{p['protocol_id']}_len{pair['length']}_pair{pair['pair_number']}"
                for label in ('valid', 'invalid'):
                    tid = pair_id + '_' + label
                    other = pair_id + ('_invalid' if label == 'valid' else '_valid')
                    events = pair[label + '_events']
                    gold = pair[label + '_reference']
                    trace = runner.execute(events=list(events), trace_id=tid, generator_seed=p['generator_seed'],
                                           paired_trace_id=other, target_length=pair['length'])
                    project_gold = rendering.render_target(trace, 'compact_delta')
                    need(stable(project_gold) == stable(gold), 'Independent/project execution disagreement: ' + tid)
                    user_prompt = rendering.render_input(instance, trace)
                    row = {'trace_id': tid, 'pair_id': pair_id, 'protocol_id': p['protocol_id'],
                           'split': 'N1_2_FEASIBILITY_ONLY', 'supervision': 'compact_delta',
                           'source_group': p['protocol_id'], 'actual_length': len(events),
                           'candidate_only': True, 'messages': [
                               {'role': 'system', 'content': system_prompt},
                               {'role': 'user', 'content': user_prompt},
                               {'role': 'assistant', 'content': json.dumps(gold, ensure_ascii=False, separators=(',', ':'))}]}
                    rendered_p, rendered_events, rendered_gold, keys, _ = overlap_helper.parse_input(row, helper)
                    need(rendered_events == events and stable(rendered_gold) == stable(gold), 'Rendered input replay disagrees')
                    need(helper.named_rule_hash(rendered_p) == helper.named_rule_hash(p), 'Rendered rules drift')
                    need(keys['named_task'] not in task_keys and keys['original_prompt'] not in prompt_keys, 'Duplicate candidate input')
                    task_keys.add(keys['named_task']); prompt_keys.add(keys['original_prompt']); checks += 1
                    group_rows.append(row)
            need(len(group_rows) == 8, 'Wrong candidate group size')
            need(sum(loads(r['messages'][2]['content'])['is_valid'] for r in group_rows) == 4, 'Unbalanced candidate group')
            signatures.add(signature); protocols.append(p); rows.extend(group_rows)
            details.append({'protocol_id': p['protocol_id'], 'attempt': attempt,
                'topology_certificate': signature, 'named_rule_sha256': helper.named_rule_hash(p),
                'capacity': chosen['capacity'], 'coverage': chosen['coverage'],
                'added_edges': sorted(extra), 'pairs': chosen['pairs']})
            if len(protocols) % 24 == 0:
                print(f"Checked {len(protocols)}/{args.probe_groups} candidate structures; {len(rows)} paired inputs", flush=True)
            if len(protocols) == args.probe_groups:
                break
        need(len(protocols) == args.probe_groups, 'Capacity probe target not reached; do not silently use fewer groups')
        valid = sum(loads(r['messages'][2]['content'])['is_valid'] for r in rows)
        position_counts = {}
        for length in LENGTHS:
            position_counts[str(length)] = dict(sorted(Counter(pair['invalid_step'] for d in details for pair in d['pairs'] if pair['length'] == length).items()))
            need(set(position_counts[str(length)].values()) == {args.probe_groups * 2 // 3}, 'Invalid-position balance failed')
        report.update({
            'candidate_groups': len(protocols), 'candidate_inputs': len(rows), 'valid': valid, 'invalid': len(rows) - valid,
            'validated_pairs': len(rows) // 2, 'independent_project_render_checks': checks,
            'distinct_conservative_topology_certificates': len(signatures),
            'original_protocol_ids_screened': len(registry), 'original_signature_matches': len(signatures & old_signatures),
            'rejected_attempts': dict(rejected), 'invalid_positions_by_length': position_counts,
            'source_system_prompt_sha256': hashlib.sha256(system_prompt.encode('utf-8')).hexdigest(),
            'source_system_prompt_hash_definition': 'SHA256 of original system prompt UTF-8 bytes',
            'candidate_group_definition': 'One separately generated, conservatively topology-distinct rooted FSM; IDs alone never establish new structures.',
            'design': {'seed': SEED, 'states': 8, 'transitions': 11, 'event_vocabulary': list(EVENTS),
                'motif': 'Expanded branch + self-loop + backward return + extra edge, not old motif strata',
                'lengths': list(LENGTHS), 'pairs_per_length': 2,
                'invalid_positions': 'Balanced within each length across 1, L/2, L; full suffix retained',
                'pair_selection': 'Outcome-free greedy coverage of added edges, seeded tie order; every valid path traverses an added edge; each group covers at least two added edges',
                'rule_order': 'One seeded shuffled order per protocol shared by all its inputs',
                'interior_state_names': 'Seeded permutation; S0 initial, S7 terminal',
                'event_assignment': 'Uses original event words with varied assignments; all declared words used somewhere; not a pure-topology-only comparison',
                'reference': 'Original compact_delta semantics, including legal self-loops and nonterminal valid endings',
                'outcome_selection': 'None; no predictions or correctness scores are read',
                'sample_size': '96 is the default CPU capacity probe, NOT a frozen or power-validated confirmation size'},
            'novelty': {'method': 'Event-erased rooted terminal-colored directed MULTIGRAPH refinement; n+1 rounds; unequal signatures certify nonisomorphism subject to SHA256; equal signatures conservatively rejected, not proved isomorphic',
                'within_candidate_pool': 'PASS, also checked after simultaneous global state/event renaming',
                'original_release': 'PASS against all 300 registered protocols; no signature matches',
                'all_training_tuning_sources': 'NOT VERIFIED beyond the original release',
                'guarded_E1_E2_engineering_sources': 'NOT VERIFIED; required before final data freeze'},
            'limits': [
                'Feasibility candidates are NOT the frozen confirmation dataset; all model inference is forbidden for this stage.',
                'The same eight-state count does not isolate topology: connectivity, rule count, event assignments and prompt lengths change.',
                'Short/long paths differ in events and mutation positions; no pure length-causal claim.',
                'Different whole-graph certificates do not imply disjoint subgraphs, independently learned rules, or unseen model pretraining content.',
                'Some edges/states may remain unvisited; coverage is explicitly reported and must be reviewed.',
                'Complete previous-source exclusion, tokenizer budgets, precision planning, analysis freeze, runtime checks and GPU inference are pending.'],
            'coverage_summary': {key: {'minimum': min(d['coverage'][key] for d in details),
                                       'maximum': max(d['coverage'][key] for d in details)}
                                 for key in ('states_visited_by_valid_paths', 'edges_visited_by_valid_paths', 'extension_edges_visited')},
            'sources': list(bound.values())})
        for path, expected in old_bytes.items():
            need(sha(path) == expected, 'Bound source changed during feasibility check: ' + path)
        need(not any(k in sys.modules for k in ('torch', 'transformers', 'peft')), 'Unexpected model-package import')
        report['source_bytes_rechecked'] = True
        report['status'] = 'FEASIBILITY_PASS_NOT_FROZEN_NOT_FOR_INFERENCE'
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        write_rows(out / 'candidate_protocols.jsonl', protocols)
        write_rows(out / 'candidate_inputs.jsonl', rows)
        write_json(out / 'capacity_and_pairs.json', details)
        write_json(out / 'report.json', report)
        lines = ['=== N1.2 STRUCTURAL-EXTENSION FEASIBILITY ===', 'status: ' + report['status'],
            f'Capacity probe: {len(protocols)} structures / {len(rows)} candidate inputs; valid/invalid={valid}/{len(rows)-valid}',
            f'Exact lengths: 4 and 8; two distinct valid traces per length; validated pairs={len(rows)//2}',
            f'Independent/project/rendered-reference agreement: {checks}/{len(rows)}',
            f'Conservative topology certificates: {len(signatures)} distinct; original-release matches=0/{len(protocols)}',
            'Global state/event renaming invariance: PASS (candidate pool and constructed tests)',
            'Invalid-position counts: ' + stable(position_counts),
            'Valid-path coverage ranges: ' + stable(report['coverage_summary']),
            'Original system prompt and complete-output semantics retained; state count=8; rules=11.',
            'Structure, rule count and event assignments differ from the original generator; not a pure-topology or pure-length claim.',
            'Full prior-source exclusions / tokenizer / statistical size / frozen analysis: NOT DONE.',
            'GPU/model inference/training: NOT RUN. Do not feed these feasibility candidates to a model.',
            'Original bound source bytes: UNCHANGED',
            'Saved: ' + str(out / 'report.json')]
        (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        (out / 'README_NOT_FOR_INFERENCE.txt').write_text(
            'CPU feasibility output only. NOT a frozen confirmation set.\nDo not launch inference or promote candidates without prior-source exclusions, tokenizer checks, design review and analysis freeze.\n', encoding='utf-8')
        files = sorted(p for p in out.iterdir() if p.is_file())
        (out / 'sha256sums.txt').write_text(''.join(sha(p) + '  ' + p.name + '\n' for p in files), encoding='utf-8')
        print('\n' + '\n'.join(lines), flush=True)
    except Exception as exc:
        report.update(status='FAILED_DO_NOT_PROCEED', error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
        write_json(out / 'error.json', report)
        raise


if __name__ == '__main__':
    main()
