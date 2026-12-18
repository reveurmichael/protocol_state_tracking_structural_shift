"""Portable audit helpers for archived S13/S15 outputs (no model imports)."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import strict_scoring
from semantic_scoring import semantic_fields
import recorded_scoring as scoring


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    path = Path(path)
    data = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return json.loads(data)


def rows(path):
    path = Path(path)
    data = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    need(data.endswith(b'\n'), 'Incomplete JSONL tail: ' + path.name)
    return [json.loads(line) for line in data.splitlines()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_hashes(data_dir):
    root = Path(data_dir).resolve()
    manifest = read(root / 'SHA256SUMS.json')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.json'}
    need(actual == set(manifest), 'Published file inventory differs')
    for name, expected in manifest.items():
        path = (root / name).resolve()
        need(path.is_relative_to(root) and path.is_file(), 'Unsafe or missing file')
        need(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Hash differs: ' + name)
    return len(manifest)


def replay(messages):
    """Replay the stated transition rules; terminal-state membership is irrelevant."""
    need([m['role'] for m in messages] == ['system', 'user'], 'Unexpected task messages')
    text = messages[1]['content']
    protocol, trace_tail = text.split('\nTRACE:\n', 1)
    trace = trace_tail.split('\nTASK:\n', 1)[0]
    start = re.search(r'^initial_state: (\S+)$', trace, re.M)
    need(start is not None, 'Initial state missing')
    rules = re.findall(r'^\s+(\S+) \+ (\S+) -> (\S+)\s*$', protocol, re.M)
    transitions = {(s, event): target for s, event, target in rules}
    need(len(transitions) == len(rules), 'Duplicate transition keys')
    numbered = re.findall(r'^\s+(\d+)\. (\S+)\s*$', trace, re.M)
    need([int(i) for i, _ in numbered] == list(range(1, len(numbered) + 1)), 'Event order differs')
    state = start[1]
    changes = []
    for i, event in numbered:
        step = int(i)
        target = transitions.get((state, event))
        if target is None:
            return {'is_valid': False, 'state_changes': changes, 'first_invalid_step': step}
        changes.append({'step': step, 'from': state, 'to': target})
        state = target
    return {'is_valid': True, 'state_changes': changes, 'first_invalid_step': None}


def check_reference_set(refs, groups, prompts):
    need(len(refs) == len({r['trace_id'] for r in refs}) == 192, 'Expected 192 unique inputs')
    need(len(groups) == len({g['protocol_id'] for g in groups}) == 24, 'Expected 24 protocols')
    need(set(prompts) == {r['trace_id'] for r in refs}, 'Prompt coverage differs')
    need(sum(r['gold']['is_valid'] for r in refs) == 96, 'Validity denominator differs')
    for ref in refs:
        need(replay(prompts[ref['trace_id']]) == ref['gold'], 'Replay reference differs: ' + ref['trace_id'])
    grouped = {g['protocol_id']: set(g['trace_ids']) for g in groups}
    for pid, ids in grouped.items():
        need(ids == {r['trace_id'] for r in refs if r['protocol_id'] == pid} and len(ids) == 8, 'Incomplete protocol')


def validate_raw(row, controls, mode, cap):
    ids = row['generated_token_ids']
    need(type(row['budget_hit']) is bool and row['budget_hit'] == (len(ids) == cap), 'Budget flag differs')
    need(len(ids) <= cap and all(type(i) is int and 0 <= i < controls['vocab_size'] for i in ids), 'Invalid generated IDs')
    need(isinstance(row['latency_seconds'], (int, float)) and math.isfinite(row['latency_seconds'])
         and row['latency_seconds'] >= 0, 'Invalid latency')
    if row['status'] == 'generated':
        boundary = scoring.native(ids, mode, controls)
        need(boundary == row['native_boundary'] and row['error'] is None, 'Native token boundary differs')
        raw = row['raw_prediction']
        need(isinstance(raw, str), 'Missing raw text')
        # These archived tokenizer control spellings are checked in addition to token IDs.
        stop = {248046: '<|im_end|>', 248044: '<|endoftext|>'}.get(boundary['terminal_stop'])
        if stop:
            need(raw.endswith(stop), 'Terminal text marker differs')
            raw = raw[:-len(stop)]
        if boundary['status'] == 'answer_span':
            if mode == 'on':
                need(raw.count('</think>') == 1, 'Native text boundary differs')
                raw = raw.split('</think>', 1)[1]
            need(raw == row['scoring_text'], 'Final text span differs')
        else:
            need(row['scoring_text'] is None, 'Invalid boundary received scoring text')
    else:
        need(row['status'] == 'generation_error' and row['scoring_text'] is None
             and row['raw_prediction'] is None and row['native_boundary'] is None, 'Invalid retained failure')


def score_record(ref, row, condition=None):
    result = scoring.score(ref, row['scoring_text'], strict_scoring, semantic_fields)
    flags = scoring.flags(ref, row, result)
    boundary = row['native_boundary']
    flags['missing_final'] = row['status'] == 'generated' and boundary['status'] != 'answer_span'
    record = {k: ref[k] for k in ('trace_id', 'protocol_id', 'pair_id', 'actual_length')}
    record.update(result, gold_is_valid=ref['gold']['is_valid'], flags=flags,
                  native_boundary=boundary, scoring_text=row['scoring_text'],
                  generated_tokens=len(row['generated_token_ids']), latency_seconds=row['latency_seconds'])
    if condition is not None:
        record.update(condition=condition, input_tokens=len(row['prompt_ids']),
                      final_tokens=boundary['final_tokens'] if boundary else 0, status=row['status'])
    return record


def numeric_equal(actual, expected, path=''):
    """Compare all numeric descendants; prose metadata is not a numeric result."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            if isinstance(value, (dict, list, int, float, bool)) or value is None:
                need(key in actual, 'Missing numeric key: ' + path + '/' + key)
                numeric_equal(actual[key], value, path + '/' + key)
    elif isinstance(expected, list):
        need(len(actual) == len(expected), 'List length differs: ' + path)
        for index, (a, e) in enumerate(zip(actual, expected)):
            numeric_equal(a, e, path + '/' + str(index))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        need(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10), 'Numeric difference: ' + path)
    elif isinstance(expected, bool) or expected is None:
        need(actual == expected, 'Value differs: ' + path)


def output_report(report, output):
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
