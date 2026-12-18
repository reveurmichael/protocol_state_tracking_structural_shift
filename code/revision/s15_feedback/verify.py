"""Rescore the 192 reused initial and 384 single-round revision outputs."""
import argparse
import gzip
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 's13_reasoning'))
import recorded_scoring as scoring
from verification import (need, read, rows, digest, verify_hashes, check_reference_set,
                          validate_raw, score_record, numeric_equal, output_report, replay)
from feedback import feedback, revision_messages
# Avoid the S13 paired_statistics module with the same filename.
import importlib.util
spec = importlib.util.spec_from_file_location('s15_paired_statistics', Path(__file__).with_name('paired_statistics.py'))
statistics_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statistics_module)


def verify(data):
    checked_files = verify_hashes(data)
    refs = read(data / 'references.json')
    groups = read(data / 'groups.json')
    requests = read(data / 'requests.json.gz')
    binding = read(data / 'binding.json')
    plan = read(data / 'plan.json')
    archived = read(data / 'archived_analysis.json')
    prompts = {r['trace_id']: r['messages'][:2] for r in requests}
    check_reference_set(refs, groups, prompts)
    reference = {r['trace_id']: r for r in refs}
    initial = rows(data / 'raw/direct.jsonl.gz')
    revisions = rows(data / 'raw/revisions.jsonl.gz')
    need(hashlib.sha256(gzip.decompress((data / 'raw/direct.jsonl.gz').read_bytes())).hexdigest()
         == plan['source_raw_sha256'], 'Original direct-output hash differs')
    need(hashlib.sha256(gzip.decompress((data / 'requests.json.gz').read_bytes())).hexdigest()
         == binding['requests_sha256'], 'Original frozen-request hash differs')
    need(len(initial) == 192 and len(revisions) == len(requests) == 384, 'Outcome denominator differs')
    initial_by_id = {r['trace_id']: r for r in initial}
    need(len(initial_by_id) == 192, 'Duplicate initial input')
    details = {'direct': []}
    for row in initial:
        validate_raw(row, binding['controls'], 'off', 2048)
        details['direct'].append(score_record(reference[row['trace_id']], row, 'direct'))
    by_arm = {'self_review': {}, 'rule_feedback': {}}
    for ordinal, (request, row) in enumerate(zip(requests, revisions)):
        tid = request['trace_id']
        arm = request['arm']
        need(arm in by_arm and tid not in by_arm[arm], 'Duplicate/unexpected revision request')
        need(row['ordinal'] == ordinal and row['request_sha256'] == digest(request), 'Request binding differs')
        need(row['binding_sha256'] == archived['binding_sha256'], 'Original binding hash differs')
        need(row['adapter_sha256'] is None, 'Unexpected trained adapter')
        for key in ('trace_id', 'protocol_id', 'pair_id', 'actual_length', 'arm', 'prompt_ids', 'initial_answer_sha256'):
            need(row[key] == request[key], 'Request identity differs: ' + key)
        answer = initial_by_id[tid]['scoring_text']
        need(request['initial_answer_sha256'] == digest(answer), 'Initial answer differs')
        signal = feedback(answer, replay(prompts[tid]))
        need(set(signal) <= {'code', 'first_record_index'}, 'Unexpected feedback disclosure')
        need(request['messages'] == revision_messages(prompts[tid], answer, arm, signal), 'Revision messages differ')
        need(len(row['prompt_ids']) <= 1536, 'Revision input cap exceeded')
        validate_raw(row, binding['controls'], 'off', 1024)
        by_arm[arm][tid] = score_record(reference[tid], row, arm)
    for arm, mapping in by_arm.items():
        need(set(mapping) == set(initial_by_id), 'Revision input coverage differs')
        details[arm] = [mapping[r['trace_id']] for r in initial]
    for condition, records in details.items():
        need(records == rows(data / 'archived_scores' / (condition + '.jsonl.gz')), 'Archived per-row scores differ: ' + condition)
    report = statistics_module.compute_report(details, groups, scoring, draws=50000)
    for key, value in report.items():
        numeric_equal(value, archived[key], key)
    counts = {c: report['results'][c]['all']['metrics']['StrictEM']['numerator'] for c in details}
    need(counts == {'direct': 78, 'self_review': 82, 'rule_feedback': 88}, 'v17 strict counts differ')
    return {'status': 'PASS', 'hashed_files': checked_files, 'replayed_references': 192,
            'verified_revision_requests': 384, 'rescored_outputs': 576,
            'all_archived_per_row_scores_match': True,
            'all_numeric_aggregates_and_50000_draw_intervals_match': True,
            'strict_correct_out_of_192': counts,
            'length_conditioned_strict_counts': {
                length: {c: report['results'][c][length]['metrics']['StrictEM']['numerator'] for c in details}
                for length in ('length4', 'length8')},
            'repairs_and_regressions': report['direct_repair_regression']['all'],
            'primary': report['primary'],
            'costs': {c: report['results'][c]['all']['cost'] for c in details},
            'scope': 'One revision per arm; CPU rescore, feedback/message and saved boundary checks; no new model calls.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[3] / 'data/revision/s15_feedback')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output_report(verify(args.data), args.output)
