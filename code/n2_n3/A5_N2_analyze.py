"""CPU analyzer for N2 clean extension across five FIXED checkpoints.

Imported by the independently bound N2 controller. The caller verifies source
and result hashes before calling analyze(ctx) and writes the final receipt.
No model inference, significance test, or modification of N1 results occurs.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

MODELS = ('seed42', 'seed43', 'seed44', 'seed45', 'seed46')
SLICES = ('all', 'length4', 'length8')
CELLS = tuple(r+j for r in 'CWU' for j in 'CWU')
DRAWS = 20000
BOOTSTRAP_SEED = 2026111905
METRICS = ('StrictEM', 'SemV', 'SemR', 'SemJ', 'FR', 'FA',
           'first_invalid_step_accuracy_on_invalid', 'json_syntax',
           'typed_schema', 'internal_consistency', 'unscored_validity',
           'unusable_records', 'unscored_validity_on_valid',
           'unscored_validity_on_invalid', 'token_limit_hits',
           'pair_complete_accuracy') + tuple('joint_'+c for c in CELLS)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                             allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_jsonl(path, values):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for value in values:
            f.write(stable(value)+'\n')
    tmp.replace(path)


def rate(n, d):
    need(type(n) is int and type(d) is int and 0 <= n <= d,
         'Invalid integer rate numerator/denominator')
    return {'numerator': n, 'denominator': d,
            'percent': 100*n/d if d else None}


def validate_context(ctx):
    """Coverage only; the caller must additionally verify frozen source hashes."""
    inputs, refs, groups, saved = (ctx[k] for k in ('inputs', 'refs', 'groups', 'saved'))
    need(isinstance(inputs, dict) and isinstance(refs, dict), 'Use trace-keyed inputs and refs')
    need(len(inputs) == 768 and set(inputs) == set(refs), 'Expected 768 input/reference pairs')
    need(set(saved) == set(MODELS), 'Missing/extra fixed checkpoint')
    need(set(ctx['helpers']) >= {'strict', 'semantic', 'joint'}, 'Missing bound scoring helpers')
    need(isinstance(ctx['config_hash'], str) and len(ctx['config_hash']) == 64,
         'Missing N2 configuration hash')
    need(len(groups) == 96 and len({g['protocol_id'] for g in groups}) == 96,
         'Expected 96 protocol groups')
    need(sorted(Counter(g['stratum'] for g in groups).values()) == [32, 32, 32],
         'Expected 3 fixed allocation strata of 32')
    members = []
    pairs = defaultdict(list)
    for tid, row in inputs.items():
        ref = refs[tid]
        need(row['trace_id'] == ref['trace_id'] == tid, 'Input/reference trace identity mismatch')
        need([m['role'] for m in row['messages']] == ['system', 'user'],
             'Input contains unexpected roles/reference answer')
        for key in ('protocol_id', 'pair_id', 'source_group', 'actual_length'):
            need(row[key] == ref[key], 'Input/reference metadata mismatch: '+key)
        need(type(ref['gold']['is_valid']) is bool and row['actual_length'] in (4, 8),
             'Invalid reference class/length')
        need(isinstance(ref['initial_state'], str), 'Missing input initial state')
        pairs[row['pair_id']].append(tid)
    need(len(pairs) == 384, 'Expected 384 original validity pairs')
    for pair in pairs.values():
        need(len(pair) == 2 and {refs[t]['gold']['is_valid'] for t in pair} == {True, False},
             'Invalid/incomplete validity pair')
        need(len({(refs[t]['protocol_id'], refs[t]['actual_length']) for t in pair}) == 1,
             'Pair crosses protocol or length')
    for group in groups:
        tids = group['trace_ids']
        need(len(tids) == len(set(tids)) == 8, 'Invalid protocol group size')
        need(all(t in refs and refs[t]['protocol_id'] == group['protocol_id'] for t in tids),
             'Cross-protocol group membership')
        for length in (4, 8):
            selected = [refs[t] for t in tids if refs[t]['actual_length'] == length]
            need(len(selected) == 4 and sum(r['gold']['is_valid'] for r in selected) == 2,
                 'Protocol/length cell is not balanced')
        members.extend(tids)
    need(len(members) == len(set(members)) == 768 and set(members) == set(inputs),
         'Protocol-group membership does not partition all inputs')
    for model in MODELS:
        need(set(saved[model]) == set(inputs), 'Output coverage mismatch: '+model)
        for tid, result in saved[model].items():
            need(isinstance(result.get('raw_prediction'), str), 'Raw string missing')
            if 'trace_id' in result:
                need(result['trace_id'] == tid, 'Saved trace identity mismatch')
            g = result.get('generation')
            need(isinstance(g, dict) and type(g.get('token_count')) is int and
                 0 < g['token_count'] <= 256 and type(g.get('hit_max_new_tokens')) is bool,
                 'Missing/invalid generation metadata')
            need(g['hit_max_new_tokens'] == (g['token_count'] >= 256), 'Generation budget flag mismatch')
            if 'raw_prediction' in g:
                need(g['raw_prediction'] == result['raw_prediction'], 'Raw/generation text disagreement')
            # Old44/46 retain their N1 config_hash. Caller verifies their N1 receipt,
            # not against the new N2 hash; never rewrite those source records.
    return sorted(groups, key=lambda g: g['protocol_id'])


def flags(scored, gold_valid, hit):
    s, t = scored['strict'], scored['semantic']
    cell = t['cell']
    need(cell in CELLS, 'Unexpected semantic joint cell')
    values = {
        'StrictEM': (s['complete_correct'], 1),
        'SemV': (t['validity_correct'], 1), 'SemR': (t['records_correct'], 1),
        'SemJ': (t['joint_correct'], 1),
        'FR': (t['false_rejection'], int(gold_valid)),
        'FA': (t['false_acceptance'], int(not gold_valid)),
        'first_invalid_step_accuracy_on_invalid':
            (s['invalid_step_correct'] and not gold_valid, int(not gold_valid)),
        'json_syntax': (s['json_syntax_valid'], 1),
        'typed_schema': (s['typed_schema_valid'], 1),
        'internal_consistency': (s['internally_consistent'], 1),
        'unscored_validity': (t['validity_unscored'], 1),
        'unusable_records': (t['records_unusable'], 1),
        'unscored_validity_on_valid': (t['validity_unscored'] and gold_valid, int(gold_valid)),
        'unscored_validity_on_invalid': (t['validity_unscored'] and not gold_valid, int(not gold_valid)),
        'token_limit_hits': (hit, 1),
    }
    values.update({'joint_'+c: (cell == c, 1) for c in CELLS})
    return values


def aggregate(refs, scores, results):
    """Sufficient counts; keep every malformed/unusable output in denominators."""
    totals = {metric: [0, 0] for metric in METRICS}
    pairs = defaultdict(list)
    need(bool(refs), 'Empty protocol/slice')
    for ref in refs:
        tid = ref['trace_id']
        for metric, (n, d) in flags(scores[tid], ref['gold']['is_valid'],
                results[tid]['generation']['hit_max_new_tokens']).items():
            totals[metric][0] += int(n)
            totals[metric][1] += int(d)
        pairs[ref['pair_id']].append(ref)
    for members in pairs.values():
        need(len(members) == 2 and {r['gold']['is_valid'] for r in members} == {True, False},
             'Incomplete pair passed to group aggregation')
        totals['pair_complete_accuracy'][0] += int(all(scores[r['trace_id']]['strict']['complete_correct']
                                                     for r in members))
        totals['pair_complete_accuracy'][1] += 1
    need(all(0 <= n <= d and d > 0 for n, d in totals.values()), 'Invalid metric counts')
    n = len(refs)
    joint = {c: totals['joint_'+c][0] for c in CELLS}
    need(sum(joint.values()) == n, 'Joint counts do not conserve total')
    need(sum(joint['C'+j] for j in 'CWU') == totals['SemR'][0], 'Record marginal mismatch')
    need(sum(joint[r+'C'] for r in 'CWU') == totals['SemV'][0], 'Judgment marginal mismatch')
    need(joint['CC'] == totals['SemJ'][0], 'Joint success mismatch')
    need(n-totals['SemV'][0] == totals['FR'][0]+totals['FA'][0]+totals['unscored_validity'][0],
         'Validity error/FR/FA/U conservation failed')
    return totals


def summarize(refs, scores, results, groups, slice_name):
    selected = {t: r for t, r in refs.items()
                if slice_name == 'all' or r['actual_length'] == int(slice_name[-1])}
    group_statistics = {}
    totals = {m: [0, 0] for m in METRICS}
    for group in groups:
        subset = [selected[t] for t in group['trace_ids'] if t in selected]
        counts = aggregate(subset, scores, results)
        group_statistics[group['protocol_id']] = counts
        for metric, (n, d) in counts.items():
            totals[metric][0] += n; totals[metric][1] += d
    # N2 repeats the N1 balanced protocol design. Equal denominators justify
    # averaging protocol ratios; do not silently generalize to imbalanced data.
    for metric in METRICS:
        need(len({v[metric][1] for v in group_statistics.values()}) == 1,
             'Unequal protocol denominators: '+metric)
    joint_by_gold = {}
    strict_joint_by_gold = {}
    for label in ('all', 'valid', 'invalid'):
        tids = [t for t, r in selected.items() if label == 'all' or r['gold']['is_valid'] == (label == 'valid')]
        for mode, dest in (('semantic', joint_by_gold), ('strict', strict_joint_by_gold)):
            counts = Counter(scores[t][mode]['cell'] for t in tids)
            dest[label] = {c: rate(counts[c], len(tids)) for c in CELLS}
    return {'count': len(selected), 'protocols': len(groups),
        'valid_count': sum(r['gold']['is_valid'] for r in selected.values()),
        'invalid_count': sum(not r['gold']['is_valid'] for r in selected.values()),
        'metrics': {m: rate(n, d) for m, (n, d) in totals.items()},
        'semantic_joint_by_gold': joint_by_gold, 'strict_joint_by_gold': strict_joint_by_gold,
        'mean_generated_tokens': statistics.mean(results[t]['generation']['token_count'] for t in selected),
        'protocol_sufficient_statistics': group_statistics}


def bootstrap_vectors(x, strata, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """One protocol draw shared by all models, lengths and metrics.

    x shape = protocols x models x slices x metrics; values are protocol rates.
    Model-mean intervals come from each draw's mean, never averaged endpoints.
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    need(x.ndim == 4 and len(strata) == len(x) and len(x) > 0, 'Bootstrap array shape mismatch')
    need(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all(), 'Invalid probability vectors')
    need(type(draws) is int and draws > 0, 'Invalid bootstrap draws')
    n = len(x)
    members = [np.asarray([i for i, value in enumerate(strata) if value == label])
               for label in sorted(set(strata))]
    rng = np.random.default_rng(seed)
    shape = x.shape[1:]
    flat = x.reshape(n, -1)
    boot = np.empty((draws, flat.shape[1]), dtype=np.float64)
    for start in range(0, draws, 500):
        size = min(500, draws-start)
        ids = np.concatenate([g[rng.integers(0, len(g), size=(size, len(g)))] for g in members], axis=1)
        w = np.asarray([np.bincount(row, minlength=n) for row in ids], dtype=np.float64)/n
        boot[start:start+size] = w @ flat
    boot = boot.reshape((draws,)+shape)
    per_run = np.quantile(boot, [.025, .975], axis=0, method='linear')
    fixed_mean = np.quantile(boot.mean(axis=1), [.025, .975], axis=0, method='linear')
    return {'per_run': per_run, 'fixed_mean': fixed_mean}


def analyze(ctx):
    """Return complete analysis dict; caller binds implementation and receipts."""
    import numpy as np
    start = time.monotonic()
    groups = validate_context(ctx)
    out = Path(ctx['out']); out.mkdir(parents=True, exist_ok=True)
    inputs, refs, saved, helpers = (ctx[k] for k in ('inputs', 'refs', 'saved', 'helpers'))
    report = {'stage': 'N2_five_fixed_checkpoint_clean_extension',
        'status': 'N2_CLEAN_EXTENSION_ANALYZED', 'config_hash': ctx['config_hash'],
        'scope': 'Five fixed checkpoint clean outputs on the same 96 N1 protocol groups; descriptive extension after N1 results.',
        'new_formal_outputs': 2304, 'reused_N1_clean_outputs': 1536,
        'scored_records': 3840, 'unique_inputs': 768, 'unique_protocols': 96,
        'model_inference_in_analyzer': False, 'results': {}, 'fixed_run_summary': {},
        'bootstrap': {'draws': DRAWS, 'seed': BOOTSTRAP_SEED, 'interval_percent': 95,
            'unit': 'protocol group, stratified within the three fixed allocation strata',
            'shared_draws': 'All five checkpoints, lengths, metrics use identical protocol resamples.',
            'fixed_mean_method': 'Equal-weight mean across the five fixed checkpoints inside each bootstrap draw.',
            'descriptive_only': True, 'significance_tests': False,
            'population': 'Protocol variation for these fixed checkpoints; not uncertainty over new training seeds.'},
        'definitions': {'StrictEM': 'Frozen E0.2b complete output exact match; all rows in denominator.',
            'SemV_SemR_SemJ': 'Frozen E1 compatibility mapping; no gold-based output repair.',
            'FR_FA': 'Numerator/denominator among all gold-valid/gold-invalid inputs, including unscored rows.',
            'joint_cells': 'First letter record state, second judgment state: C correct, W usable wrong, U unusable/unscored.',
            'pair_complete_accuracy': 'Both members of the original validity pair StrictEM correct.',
            'across_run_sample_SD': 'Descriptive sample SD across five fixed checkpoint rates; not a standard error.',
            'length_slices': 'The same protocols at lengths4/8; does not isolate length from all input differences.'}}
    score_records = []
    all_scores = {}
    for model in MODELS:
        scores = {}
        for tid in sorted(inputs):
            ref = refs[tid]; value = saved[model][tid]
            scored = helpers['joint'].score_trace(model.removeprefix('seed'), 'N1_STRUCTURAL_CONFIRMATION',
                inputs[tid], ref['gold'], ref['pair_id'], value['raw_prediction'], ref['initial_state'],
                helpers['strict'], helpers['semantic'])
            scores[tid] = scored
            score_records.append({'model': model, 'condition': 'clean', 'trace_id': tid,
                'protocol_id': ref['protocol_id'], 'pair_id': ref['pair_id'],
                'actual_length': ref['actual_length'], 'gold_valid': ref['gold']['is_valid'],
                'source_config_hash': value.get('config_hash'), 'analysis_config_hash': ctx['config_hash'],
                'raw_prediction': value['raw_prediction'], 'strict': scored['strict'], 'semantic': scored['semantic'],
                'token_count': value['generation']['token_count'],
                'token_limit_hit': value['generation']['hit_max_new_tokens']})
        all_scores[model] = scores
        report['results'][model] = {sl: summarize(refs, scores, saved[model], groups, sl) for sl in SLICES}
        print(f'{model}: rescored 768/768 clean outputs; all/length4/length8 complete.', flush=True)
    x = np.empty((len(groups), len(MODELS), len(SLICES), len(METRICS)), dtype=np.float64)
    for gi, group in enumerate(groups):
        for mi, model in enumerate(MODELS):
            for si, sl in enumerate(SLICES):
                counts = report['results'][model][sl]['protocol_sufficient_statistics'][group['protocol_id']]
                for ki, metric in enumerate(METRICS):
                    x[gi, mi, si, ki] = counts[metric][0]/counts[metric][1]
    print(f'Protocol-stratified descriptive bootstrap: {DRAWS} shared draws (CPU only) ...', flush=True)
    intervals = bootstrap_vectors(x, [g['stratum'] for g in groups])
    flat_rows = []
    for si, sl in enumerate(SLICES):
        report['fixed_run_summary'][sl] = {}
        for ki, metric in enumerate(METRICS):
            values = [report['results'][model][sl]['metrics'][metric]['percent'] for model in MODELS]
            need(all(v is not None for v in values), 'Unexpected empty denominator in balanced N2')
            pooled_points = 100*x[:, :, si, ki].mean(axis=0)
            need(np.allclose(pooled_points, values, atol=1e-10, rtol=0), 'Protocol mean/pool mismatch')
            avg = statistics.mean(values)
            summary = {'fixed_run_count': 5, 'mean_percent': avg,
                'across_run_sample_SD_pp': statistics.stdev(values),
                'minimum_percent': min(values), 'maximum_percent': max(values),
                'descriptive_protocol_interval_95_percent': [float(100*v) for v in intervals['fixed_mean'][:, si, ki]],
                'interval_over_fixed_checkpoints_not_training_seeds': True}
            report['fixed_run_summary'][sl][metric] = summary
            flat_rows.append({'model': 'five_fixed_run_mean', 'slice': sl, 'metric': metric,
                'numerator': '', 'denominator': '', 'percent': avg,
                'protocol_CI95_lower_percent': summary['descriptive_protocol_interval_95_percent'][0],
                'protocol_CI95_upper_percent': summary['descriptive_protocol_interval_95_percent'][1],
                'across_run_sample_SD_pp': summary['across_run_sample_SD_pp']})
            for mi, model in enumerate(MODELS):
                item = report['results'][model][sl]['metrics'][metric]
                item['descriptive_protocol_interval_95_percent'] = [float(100*v) for v in intervals['per_run'][:, mi, si, ki]]
                flat_rows.append({'model': model, 'slice': sl, 'metric': metric,
                    'numerator': item['numerator'], 'denominator': item['denominator'], 'percent': item['percent'],
                    'protocol_CI95_lower_percent': item['descriptive_protocol_interval_95_percent'][0],
                    'protocol_CI95_upper_percent': item['descriptive_protocol_interval_95_percent'][1],
                    'across_run_sample_SD_pp': ''})
    report['limitations'] = [
        '3840 records reuse the same768 inputs; they are not3840 independent tasks or480 independent protocols.',
        'Only clean generation is added; this does not extend N1 intervention confirmation to five checkpoints.',
        'No intervention, head selection, threshold fitting, significance testing or training was performed here.',
        'All failures and unscorable outputs remain in fixed denominators. Semantic CC need not be StrictEM.',
        'Original Family and N1 contain different inputs and distributions; their score differences are not pure-structure causal effects.',
        'Bootstrap intervals describe protocol resampling within three fixed allocation strata, not unknown generators or new training seeds.']
    report['elapsed_analysis_seconds'] = time.monotonic()-start
    write_json(out/'analysis.json', report)
    write_jsonl(out/'scored_outputs.jsonl', score_records)
    with (out/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0])); writer.writeheader(); writer.writerows(flat_rows)
    lines = ['=== N2 FIVE-FIXED-CHECKPOINT CLEAN EXTENSION ===',
        'status: N2_CLEAN_EXTENSION_ANALYZED', 'New native outputs2304; reused N1 clean1536; scored records3840.',
        'Same768 inputs /96 protocol units; no new interventions or training.',
        'All rates in percent; FR/FA retain gold-valid/gold-invalid denominators.',
        'model slice StrictEM SemV SemR SemJ Pair FR FA Uvalid Urecords budgetHits']
    for model in MODELS:
        for sl in SLICES:
            m = report['results'][model][sl]['metrics']
            p = lambda key: f"{m[key]['percent']:.2f}"
            c = lambda key: f"{m[key]['numerator']}/{m[key]['denominator']}"
            lines.append(' '.join([model, sl, p('StrictEM'), p('SemV'), p('SemR'), p('SemJ'),
                p('pair_complete_accuracy'), c('FR'), c('FA'), c('unscored_validity'), c('unusable_records'), c('token_limit_hits')]))
    lines += ['--- Equal-weight five-fixed-run means ---']
    for sl in SLICES:
        for metric in ('StrictEM', 'SemV', 'SemR', 'FR', 'FA', 'pair_complete_accuracy'):
            s = report['fixed_run_summary'][sl][metric]; lo, hi = s['descriptive_protocol_interval_95_percent']
            lines.append(f"{sl}/{metric}: mean={s['mean_percent']:.4f}% sample_SD={s['across_run_sample_SD_pp']:.4f}pp "
                f"range=[{s['minimum_percent']:.4f},{s['maximum_percent']:.4f}]% descriptive_protocol95=[{lo:.4f},{hi:.4f}]%")
    lines += ['20000 protocol-stratified draws shared across checkpoints, lengths and metrics; descriptive95 only.',
        'Intervals do not estimate new-seed uncertainty or replace N1 adjusted confirmation intervals.',
        'Full strict/semantic joint tables and protocol sufficient statistics: analysis.json',
        'Completion receipt and final source recheck are the controller responsibility.']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'+'\n'.join(lines), flush=True)
    return report


def self_tests():
    """Constructed aggregation/uncertainty cases; no actual model results."""
    import copy
    import numpy as np
    names = []
    def check(name, ok):
        need(ok, 'N2 analyzer self-test failed: '+name); names.append(name)
    def reject(name, fn):
        try: fn()
        except ValueError: names.append(name)
        else: raise ValueError('N2 analyzer self-test did not reject: '+name)
    def case(valid, cell='CC', em=True):
        r, j = cell
        return {'strict': {'complete_correct': em, 'invalid_step_correct': not valid,
            'json_syntax_valid': True, 'typed_schema_valid': True, 'internally_consistent': True,
            'cell': cell}, 'semantic': {'cell': cell, 'validity_correct': j == 'C',
            'records_correct': r == 'C', 'joint_correct': cell == 'CC',
            'false_rejection': valid and j == 'W', 'false_acceptance': not valid and j == 'W',
            'validity_unscored': j == 'U', 'records_unusable': r == 'U'}}
    refs = [{'trace_id': 'v', 'pair_id': 'p', 'gold': {'is_valid': True}},
            {'trace_id': 'i', 'pair_id': 'p', 'gold': {'is_valid': False}}]
    results = {t: {'generation': {'hit_max_new_tokens': False}} for t in ('v','i')}
    scores = {'v': case(True), 'i': case(False)}
    got = aggregate(refs, scores, results)
    check('correct_pair', got['pair_complete_accuracy'] == [1,1])
    check('class_denominators', got['FR'][1] == got['FA'][1] == 1)
    check('all_input_denominator', got['StrictEM'] == [2,2])
    sc = copy.deepcopy(scores); sc['i'] = case(False, 'CU', False)
    got = aggregate(refs, sc, results)
    check('unscored_retained', got['SemV'] == [1,2] and got['unscored_validity'] == [1,2])
    check('unscored_not_false_acceptance', got['FA'] == [0,1])
    check('unscored_breaks_pair', got['pair_complete_accuracy'] == [0,1])
    sc = copy.deepcopy(scores); sc['i'] = case(False, 'CC', False)
    got = aggregate(refs, sc, results)
    check('semantic_CC_not_StrictEM', got['SemJ'] == [2,2] and got['StrictEM'] == [1,2])
    sc = copy.deepcopy(scores); sc['v'] = case(True, 'CW', False); sc['i'] = case(False, 'CW', False)
    got = aggregate(refs, sc, results)
    check('false_rejection_acceptance_separate', got['FR'] == got['FA'] == [1,1])
    check('record_judgment_joint', got['joint_CW'] == [2,2] and got['SemR'] == [2,2])
    rs = copy.deepcopy(results); rs['v']['generation']['hit_max_new_tokens'] = True
    check('budget_hit_retained', aggregate(refs, scores, rs)['token_limit_hits'] == [1,2])
    reject('incomplete_pair_rejected', lambda: aggregate(refs[:1], scores, results))
    reject('invalid_rate_rejected', lambda: rate(2,1))
    check('empty_denominator_NA', rate(0,0)['percent'] is None)
    strata = ['a','a','b','b']
    x = np.asarray([0,1,0,1],dtype=float).reshape(4,1,1,1)
    x = np.repeat(x,5,axis=1)
    first = bootstrap_vectors(x,strata,500,91)
    again = bootstrap_vectors(x,strata,500,91)
    check('deterministic_draws', np.array_equal(first['per_run'],again['per_run']))
    check('shared_draw_identical_models', np.array_equal(first['per_run'][:,0],first['per_run'][:,4]))
    check('duplicate_models_no_fake_precision', np.array_equal(first['per_run'][:,0],first['fixed_mean']))
    # A fixed average of complementary checkpoints must have a point interval;
    # averaging separate interval endpoints would incorrectly produce width.
    anti = np.concatenate([x[:,:1],1-x[:,:1]],axis=1)
    result = bootstrap_vectors(anti,strata,500,19)
    check('fixed_mean_computed_inside_draw', np.array_equal(result['fixed_mean'],np.full((2,1,1),.5)))
    constant_by_stratum = np.asarray([0,0,1,1],dtype=float).reshape(4,1,1,1)
    result = bootstrap_vectors(constant_by_stratum,strata,128,92)
    check('stratum_sizes_preserved', np.array_equal(result['fixed_mean'],np.full((2,1,1),.5)))
    reject('nonfinite_vectors_rejected',lambda:bootstrap_vectors(np.full((4,1,1,1),np.nan),strata,10,1))
    reject('wrong_pairing_shape_rejected',lambda:bootstrap_vectors(x,['a'],10,1))
    check('sample_SD_not_SE', statistics.stdev([0,0,0,0,1]) > statistics.stdev([0,0,0,0,1])/math.sqrt(5))
    return {'passed': len(names), 'total': len(names), 'cases': names, 'scope': 'constructed only'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    need(args.self_test, 'Run through the bound N2 controller; direct CLI supports --self-test only.')
    print(json.dumps(self_tests(), ensure_ascii=False, indent=2))
