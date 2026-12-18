"""Rescore 1,536 saved S13 outputs and reproduce all paired protocol intervals."""
import argparse
import gzip
import hashlib
from pathlib import Path
import statistics
import recorded_scoring as scoring
from paired_statistics import intervals
from verification import (need, read, rows, digest, verify_hashes, check_reference_set,
                          validate_raw, score_record, numeric_equal, output_report)


def verify(data):
    checked_files = verify_hashes(data)
    inputs = read(data / 'inputs.json')
    refs = read(data / 'references.json')
    groups = read(data / 'groups.json')
    prompts = read(data / 'prompts.json')
    check_reference_set(refs, groups, prompts)
    refs_by_id = {r['trace_id']: r for r in refs}
    pilot = read(data / 'pilot_plan.json')
    plan = read(data / 'extension_plan.json')
    archived = read(data / 'archived_analysis.json')
    details, results, table = {}, {}, {}
    expected_counts = {'base_off': 78, 'base_on': 191, 'sft101_off': 75, 'sft101_on': 191,
                       'sft102_off': 75, 'sft102_on': 189, 'sft103_off': 59, 'sft103_on': 186}
    def stats(values):
        return {'denominator': len(values), 'mean': statistics.fmean(values),
                'sum': sum(values), 'maximum': max(values)}
    for job, expected in expected_counts.items():
        raw_path = data / 'raw' / (job + '.jsonl.gz')
        raw = rows(raw_path)
        receipt = read(data / 'receipts' / (job + '.json'))
        need(hashlib.sha256(gzip.decompress(raw_path.read_bytes())).hexdigest()
             == receipt['files_sha256']['raw_outputs.jsonl'], 'Original raw receipt hash differs')
        expected_plan = digest(pilot if job.startswith(('base', 'sft101')) else plan)
        need(receipt['plan_hash'] == expected_plan, 'Frozen plan hash differs')
        need(len(raw) == 192 and [r['trace_id'] for r in raw] == [r['trace_id'] for r in inputs], 'Job coverage differs')
        mode = job.rsplit('_', 1)[1]
        records = []
        for row, inp in zip(raw, inputs):
            need(row['job'] == job and row['prompt_ids'] == inp[mode + '_ids'], 'Input/job differs')
            need(row['plan_hash'] == expected_plan and row['adapter_sha256']
                 == receipt['result']['adapter_sha256'], 'Plan/adapter identity differs')
            for key in ('trace_id', 'protocol_id', 'pair_id', 'actual_length'):
                need(row[key] == inp[key], 'Input identity differs')
            validate_raw(row, plan['controls'], mode, 2048)
            records.append(score_record(refs_by_id[row['trace_id']], row))
        need(records == rows(data / 'archived_scores' / (job + '.jsonl.gz')), 'Archived per-row scores differ: ' + job)
        details[job] = records
        results[job] = {}
        for length in (None, 4, 8):
            selected = [r for r in records if length is None or r['actual_length'] == length]
            agg = scoring.aggregate(selected)
            valid = [r for r in selected if r['native_boundary'] and r['native_boundary']['status'] == 'answer_span']
            agg['cost']['final_answer_tokens_all_rows'] = stats([r['native_boundary']['final_tokens'] if r['native_boundary'] else 0 for r in selected])
            agg['cost']['final_answer_tokens_valid_boundary_only'] = stats([r['native_boundary']['final_tokens'] for r in valid]) if valid else None
            results[job]['all' if length is None else 'length' + str(length)] = agg
        numeric_equal(results[job], archived['results'][job], job)
        all_result = results[job]['all']
        need(all_result['metrics']['StrictEM']['numerator'] == expected, 'v17 strict count differs')
        table[job] = {'strict_correct': expected, 'denominator': 192,
                      'percent': all_result['metrics']['StrictEM']['percent'],
                      'generated_tokens_mean': all_result['cost']['generated_tokens']['mean'],
                      'seconds_mean': all_result['cost']['latency_seconds']['mean']}
    paired = intervals(details, groups, draws=50000)
    numeric_equal(paired, archived['paired_intervals'], 'paired_intervals')
    mean_sft = {
        'off_percent': statistics.fmean(table[f'sft{s}_off']['percent'] for s in (101, 102, 103)),
        'high_percent': statistics.fmean(table[f'sft{s}_on']['percent'] for s in (101, 102, 103)),
        'high_generated_tokens_mean': statistics.fmean(table[f'sft{s}_on']['generated_tokens_mean'] for s in (101, 102, 103)),
        'high_seconds_mean': statistics.fmean(table[f'sft{s}_on']['seconds_mean'] for s in (101, 102, 103)),
    }
    need([round(v, 2) for v in mean_sft.values()] == [36.28, 98.26, 150.56, 32.55], 'v17 SFT mean row differs')
    return {'status': 'PASS', 'hashed_files': checked_files, 'replayed_references': 192,
            'rescored_outputs': 1536, 'all_archived_per_row_scores_match': True,
            'all_numeric_aggregates_and_50000_draw_intervals_match': True,
            'table_s13': table, 'equal_weight_sft_mean': mean_sft,
            'primary': paired['all/mean3_on_minus_off'],
            'scope': 'CPU rescore and recorded token/text-boundary checks; no tokenizer re-encoding or model generation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[3] / 'data/revision/s13_reasoning')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output_report(verify(args.data), args.output)
