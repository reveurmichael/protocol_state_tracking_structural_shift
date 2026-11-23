"""CPU source/coverage inventory for N2 clean extension and N3 ID sensitivity.

No torch/model/tokenizer import, inference, scoring of model answers, or old-file
writes. This is not a runner, a design freeze, or a runtime preflight.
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

ROOT = Path('/root/autodl-tmp/protocol-state-tracking')
PLAN_HASH = 'afd79325c9d79fe3420ff782508d8216fd19652d3ff24321e0a07dfacef0fd73'
CONFIG_HASH = '46b7aa2cacafdb551c95ec7b02aff2a87e88be0a048f8f46f6c5d40f3542de66'
OVERLAP_SHA = 'da1f599ab90b5f0b3297d2220ed0df9f35f36b123fda3559e65205bc89695afe'
S1_SHA = 'a026417fa06ef1bea98b9abedf52ac949637c12b93f67d48f52b1d7424eb8818'
HELPERS = {
    'A5_N1_inventory.py': 'f19b8a09fd3c8fb6d4ed156b72e052366c2a00b3b35a64c096046a5fe77813f7',
    'A5_N1_audit_overlap.py': '752b72aeb0cd9836ba664208135516dba89a31c03e04efde18c19cb4c2a9b2ca',
}
COUNTS = {'train': 1626, 'dev': 360, 'test_id': 360,
          'test_family_ood': 1200, 'test_length_ood': 220}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parse(text):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            need(key not in out, 'Duplicate JSON key: ' + key)
            out[key] = value
        return out
    def bad(value):
        raise ValueError('Nonfinite JSON: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad)


def read(path):
    return parse(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    result = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                value = parse(line)
                need(isinstance(value, dict), f'Nonobject row: {path}:{line_no}')
                result.append(value)
    return result


def index(values, key='trace_id'):
    out = {}
    for value in values:
        k = value.get(key)
        need(isinstance(k, str) and k and k not in out,
             'Missing/duplicate ' + key + ': ' + str(k))
        out[k] = value
    return out


def filename(name):
    need(isinstance(name, str) and name not in ('', '.', '..') and
         '/' not in name and '\\' not in name and ':' not in name,
         'Unsafe filename: ' + str(name))
    return name


class Audit:
    def __init__(self):
        self.files = {}

    def check(self, path, expected=None, size=None):
        p = Path(path).resolve()
        need(p.is_file(), 'Missing source: ' + str(p))
        h = sha(p)
        need(expected is None or h == expected, 'Source hash mismatch: ' + str(p))
        need(size is None or p.stat().st_size == size, 'Source size mismatch: ' + str(p))
        prior = self.files.get(str(p))
        need(prior is None or h == prior['sha256'], 'Source changed during check: ' + str(p))
        self.files[str(p)] = {'path': str(p), 'sha256': h, 'bytes': p.stat().st_size}
        return p

    def bound(self, item):
        need(isinstance(item.get('sha256'), str) and len(item['sha256']) == 64,
             'Missing bound hash')
        return self.check(item['path'], item['sha256'], item.get('bytes'))

    def recheck(self):
        for item in list(self.files.values()):
            self.bound(item)


def manifest(folder, audit):
    seen = set()
    p = audit.check(Path(folder) / 'sha256sums.txt')
    for line in p.read_text(encoding='utf-8').splitlines():
        h, name = line.split('  ', 1)
        filename(name)
        need(re.fullmatch(r'[0-9a-f]{64}', h) and name not in seen,
             'Invalid/repeated manifest entry')
        seen.add(name)
        audit.check(Path(folder) / name, h)
    return seen


def check_n1_data(folder, audit):
    members = manifest(folder, audit)
    need({'plan.json', 'report.json'} <= members, 'Missing frozen plan/receipt')
    envelope = read(folder / 'plan.json')
    plan = envelope['plan']
    need(envelope['plan_hash'] == PLAN_HASH and digest(plan) == PLAN_HASH,
         'Frozen N1 plan identity mismatch')
    for name, item in plan['data_files'].items():
        audit.check(folder / filename(name), item['sha256'], item['bytes'])
    inputs = index(rows(folder / 'inputs.jsonl'))
    refs = index(rows(folder / 'references.jsonl'))
    tokens = index(read(folder / 'tokenization_checks.json'))
    groups = read(folder / 'protocol_groups.json')
    need(len(inputs) == 768 and set(inputs) == set(refs) == set(tokens),
         'N1 input/reference/token coverage mismatch')
    pairs = defaultdict(list)
    for tid, row in inputs.items():
        need(re.fullmatch(r'[A-Za-z0-9_-]+', tid), 'Unsafe trace ID')
        need([m.get('role') for m in row['messages']] == ['system', 'user'],
             'N1 input includes unexpected role/reference')
        need(all(isinstance(m.get('content'), str) for m in row['messages']), 'Nontext input')
        ref = refs[tid]
        for k in ('protocol_id', 'source_group', 'pair_id', 'actual_length'):
            need(stable(row[k]) == stable(ref[k]), 'N1 input/reference mismatch: ' + k)
        need(type(ref['gold']['is_valid']) is bool, 'Invalid reference Boolean')
        need(len(ref['events']) == row['actual_length'] in (4, 8), 'N1 length mismatch')
        pairs[row['pair_id']].append(ref)
        for k in ('prompt_sha256', 'input_ids_sha256'):
            need(re.fullmatch(r'[0-9a-f]{64}', tokens[tid][k]), 'Invalid saved token hash')
    need(len(pairs) == 384 and all(len(v) == 2 and
         {x['gold']['is_valid'] for x in v} == {True, False} for v in pairs.values()),
         'N1 pair balance mismatch')
    group_index = index(groups, 'protocol_id')
    need(len(groups) == 96 and sorted(Counter(g['stratum'] for g in groups).values()) == [32]*3,
         'N1 strata/group coverage mismatch')
    gathered = []
    for pid, g in group_index.items():
        tids = g['trace_ids']
        need(len(tids) == len(set(tids)) == 8, 'Invalid N1 group size')
        need(all(inputs[t]['protocol_id'] == pid for t in tids), 'N1 group ID mismatch')
        need(Counter(inputs[t]['actual_length'] for t in tids) == {4: 4, 8: 4},
             'N1 within-group lengths mismatch')
        need(sum(refs[t]['gold']['is_valid'] for t in tids) == 4, 'N1 group class imbalance')
        gathered.extend(tids)
    need(len(gathered) == len(set(gathered)) == 768 and set(gathered) == set(inputs),
         'N1 group membership mismatch')
    return plan, inputs, refs, tokens, {
        'groups': 96, 'inputs': 768, 'pairs': 384, 'valid': 384, 'invalid': 384,
        'strata': dict(Counter(g['stratum'] for g in groups)),
        'saved_token_hash_coverage': 768, 'fresh_tokenization_performed': False,
        'reference_replay_performed_this_step': False,
    }


def check_n1_clean(folder, inputs, refs, tokens, audit):
    receipt = read(audit.check(folder / 'analysis_complete.json'))
    need(receipt['status'] == 'N1_FULL_CONFIRMATION_ANALYZED' and
         receipt['native_outputs'] == 7680 and receipt['plan_hash'] == PLAN_HASH and
         receipt['config_hash'] == CONFIG_HASH, 'N1 final receipt mismatch')
    for name, h in receipt['files_sha256'].items():
        audit.check(folder / filename(name), h)
    config = read(folder / 'run_config.json')
    need(config['config_hash'] == CONFIG_HASH and digest(config['configuration']) == CONFIG_HASH,
         'N1 execution configuration mismatch')
    saved = {}
    for model in ('seed44', 'seed46'):
        job = folder / 'results' / model / 'clean'
        done = read(audit.check(job / 'complete.json'))
        need(done['status'] == 'COMPLETE' and done['count'] == 768 and
             done['config_hash'] == CONFIG_HASH and done['model'] == model and
             done['condition'] == 'clean' and done['all_scalings_restored'] is True,
             'N1 clean receipt mismatch: ' + model)
        expected = {tid + '.json' for tid in inputs}
        need(set(done['files_sha256']) == expected and
             {p.name for p in job.glob('*.json')} == expected | {'complete.json'},
             'N1 clean missing/extra sample files')
        for tid in inputs:
            name = tid + '.json'
            value = read(audit.check(job / name, done['files_sha256'][name]))
            for k, v in {'config_hash': CONFIG_HASH, 'model': model, 'condition': 'clean',
                         'trace_id': tid, 'protocol_id': inputs[tid]['protocol_id'],
                         'pair_id': inputs[tid]['pair_id'], 'actual_length': inputs[tid]['actual_length'],
                         'input_row_sha256': digest(inputs[tid]), 'reference_sha256': digest(refs[tid]),
                         'prompt_sha256': tokens[tid]['prompt_sha256'],
                         'input_ids_sha256': tokens[tid]['input_ids_sha256']}.items():
                need(value.get(k) == v, 'N1 clean identity mismatch: ' + k)
            raw = value.get('raw_prediction')
            need(isinstance(raw, str) and value['generation']['raw_prediction'] == raw,
                 'N1 clean raw output mismatch')
            saved[model, tid] = raw
        print(f'N1 archived {model}/clean: 768/768 raw files verified', flush=True)
    matched = set()
    for row in rows(folder / 'scored_outputs.jsonl'):
        if row['condition'] == 'clean':
            k = row['model'], row['trace_id']
            need(k in saved and k not in matched, 'Scored clean coverage mismatch')
            need(row['raw_prediction'] == saved[k], 'Scored/native clean text mismatch')
            matched.add(k)
    need(set(saved) == matched, 'Scored clean outputs incomplete')
    return config['configuration'], {'models': 2, 'clean_outputs': 1536,
        'receipt_and_raw_hashes': 'PASS', 'model_answers_rescored': False}


def load_helper(path, audit):
    audit.check(path, HELPERS[path.name])
    name = 'n2_n3_bound_' + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def capacity(selected, keys, gold):
    pair_groups = defaultdict(list)
    for tid in selected:
        pair_groups[keys[tid]['pair_id']].append(tid)
    complete = sum(len(v) == 2 and {gold[t]['is_valid'] for t in v} == {True, False}
                   for v in pair_groups.values())
    return {'inputs': len(selected), 'valid': sum(gold[t]['is_valid'] for t in selected),
        'invalid': sum(not gold[t]['is_valid'] for t in selected),
        'named_tasks': len({keys[t]['input_keys']['named_task'] for t in selected}),
        'protocol_IDs': len({keys[t]['protocol_id'] for t in selected}),
        'named_rules': len({keys[t]['input_keys']['named_rule'] for t in selected}),
        'complete_pairs': complete}


def n3_coverage(keys_by_split, gold):
    ids = keys_by_split['test_id']
    train = {r['input_keys']['named_task'] for r in keys_by_split['train'].values()}
    dev = {r['input_keys']['named_task'] for r in keys_by_split['dev'].values()}
    selections = {'original': sorted(ids),
        'exclude_train': sorted(t for t, r in ids.items() if r['input_keys']['named_task'] not in train),
        'exclude_train_and_dev': sorted(t for t, r in ids.items()
            if r['input_keys']['named_task'] not in train | dev)}
    details = {name: capacity(tids, ids, gold) for name, tids in selections.items()}
    tasks = defaultdict(list)
    pairs = defaultdict(list)
    for tid, row in ids.items():
        tasks[row['input_keys']['named_task']].append(tid)
        pairs[row['pair_id']].append(tid)
    classes = Counter()
    for tids in tasks.values():
        labels = {gold[t]['is_valid'] for t in tids}
        need(len(labels) == 1, 'Identical task has conflicting reference class')
        classes['valid' if next(iter(labels)) else 'invalid'] += 1
    signatures = set()
    for tids in pairs.values():
        need(len(tids) == 2 and {gold[t]['is_valid'] for t in tids} == {True, False},
             'Original ID pair incomplete')
        signatures.add(tuple(sorted(ids[t]['input_keys']['named_task'] for t in tids)))
    details['unique_tasks_by_class'] = dict(classes)
    details['semantic_pair_count'] = len(signatures)
    return details, selections


def prediction_coverage(values, refs, gold):
    pred = index(values)
    need(set(pred) == set(refs), 'Historical predictions missing/extra IDs')
    empty = 0
    for tid, row in pred.items():
        need(row.get('protocol_id') == refs[tid]['protocol_id'], 'Historical protocol mismatch')
        need(stable(row.get('label')) == stable(gold[tid]), 'Historical stored label mismatch')
        need(isinstance(row.get('raw_prediction'), str), 'Missing historical raw string')
        empty += not row['raw_prediction'].strip()
    return {'rows': len(pred), 'empty_raw_strings_retained': empty,
            'model_answer_JSON_parsed': False}


def main_inventory(args, report, out, audit):
    frozen = args.n1_frozen.resolve()
    plan, inputs, refs, tokens, report['n1_data'] = check_n1_data(frozen, audit)
    config, report['n1_old_clean'] = check_n1_clean(args.n1_run.resolve(), inputs, refs, tokens, audit)
    # Only import these previously audited, hash-bound CPU input parsers.
    helper_dir = args.helper_dir.resolve()
    H = load_helper(helper_dir / 'A5_N1_inventory.py', audit)
    O = load_helper(helper_dir / 'A5_N1_audit_overlap.py', audit)
    report['bound_parser_self_tests'] = O.self_tests(H)
    need(report['bound_parser_self_tests']['passed'] == report['bound_parser_self_tests']['total'],
         'Bound overlap parser self-tests failed')
    overlap_folder = args.overlap_dir.resolve()
    manifest(overlap_folder, audit)
    overlap = read(audit.check(overlap_folder / 'report.json', OVERLAP_SHA))
    need(overlap['status'] == 'OVERLAP_AUDIT_COMPLETE_DESIGN_REVIEW_REQUIRED',
         'Unexpected overlap report')
    for item in overlap['sources']:
        audit.bound(item)
    old_keys = rows(overlap_folder / 'input_keys.jsonl')
    old_by = {split: index([r for r in old_keys if r['split'] == split]) for split in COUNTS}
    raw_by, gold_by, fresh_by = {}, {}, {}
    for split, count in COUNTS.items():
        path = args.root / 'datasets/protocol_state_tracking_v1/chat/compact_delta' / (split + '.jsonl')
        source = next((v for v in overlap['sources'] if Path(v['path']).resolve() == path.resolve()), None)
        need(source is not None, 'Unbound original input: ' + str(path))
        data = index(rows(audit.bound(source)))
        need(len(data) == count and set(data) == set(old_by[split]), 'Original/key input coverage mismatch')
        raw_by[split], gold_by[split], fresh_by[split] = data, {}, {}
        for tid, row in data.items():
            prot, events, gold, keys, system_hash = O.parse_input(row, H)
            prior = old_by[split][tid]
            pair_match = re.fullmatch(r'(.+)_(valid|invalid)', tid)
            need(pair_match is not None and pair_match[1] == prior['pair_id'] and
                 (pair_match[2] == 'valid') == gold['is_valid'], 'Original pair identity mismatch')
            need(stable(keys) == stable(prior['input_keys']) and events == prior['events'] and
                 prot['protocol_id'] == prior['protocol_id'] and system_hash == prior['system_content_sha256'],
                 'Recomputed original task key differs: ' + tid)
            gold_by[split][tid] = gold
            fresh_by[split][tid] = prior
        print(f'Original references and input keys: {split} {count}/{count} PASS', flush=True)
    details, selection = n3_coverage(fresh_by, gold_by['test_id'])
    expected = {'original': (360, 180, 180, 127, 180),
                'exclude_train': (37, 6, 31, 32, 6),
                'exclude_train_and_dev': (27, 0, 27, 27, 0)}
    for name, values in expected.items():
        need(tuple(details[name][k] for k in ('inputs', 'valid', 'invalid', 'named_tasks', 'complete_pairs')) == values,
             'Previously audited ID capacity changed: ' + name)
    need(details['unique_tasks_by_class'] == {'valid': 23, 'invalid': 104} and
         details['semantic_pair_count'] == 104, 'ID task/pair class counts changed')
    report['n3_capacity'] = details
    (out / 'n3_selected_ids.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (out / 'n3_input_keys.jsonl').write_text(''.join(stable(fresh_by['test_id'][t])+'\n'
        for t in sorted(fresh_by['test_id'])), encoding='utf-8')
    inv = read(audit.check(args.s1_inventory, S1_SHA))
    need(inv['status'] == 'FILES_AND_REFERENCE_COVERAGE_PASS', 'S1 source inventory not PASS')
    report['models'] = {}
    for seed in range(42, 47):
        model = inv['models'][str(seed)]
        weight, cfg_path, run_path = (audit.bound(model[k]) for k in ('adapter_weight', 'adapter_config', 'run'))
        cfg, run = read(cfg_path), read(run_path)
        expected_adapter = args.root / 'outputs' / f'qwen3_compact_seed{seed}'
        need(weight.parent == expected_adapter.resolve() and cfg_path.parent == weight.parent and
             Path(run['adapter_path']).resolve() == weight.parent, 'Adapter/run path mismatch')
        need(Path(run['model_path']).resolve() == Path(plan['model_identity']['model_path']).resolve(),
             'Historical base path mismatch')
        need(Path(run['data_root']).resolve() == (args.root / 'datasets/protocol_state_tracking_v1/chat/compact_delta').resolve(),
             'Historical data path mismatch')
        for k, v in {'supervision': 'compact_delta', 'max_length': 1024,
                     'max_new_tokens': 256, 'do_sample': False}.items():
            need(stable(run.get(k)) == stable(v), 'Historical setting mismatch: ' + k)
        checks = {}
        for split in ('test_id', 'test_family_ood', 'test_length_ood'):
            item = model['predictions'][split]
            need(item['status'] == 'PASS', 'S1 prediction inventory was not PASS')
            checks[split] = prediction_coverage(rows(audit.bound(item)), raw_by[split], gold_by[split])
        if seed in (44, 46):
            identity = plan['model_identity']['adapters'][f'seed{seed}']
            need(model['adapter_weight']['sha256'] == identity['weight_sha256'] and
                 model['adapter_config']['sha256'] == identity['config_sha256'],
                 'N1/S1 old adapter identity mismatch')
        report['models'][f'seed{seed}'] = {
            'adapter_weight': model['adapter_weight'], 'adapter_config': model['adapter_config'],
            'historical_run': model['run'], 'historical_predictions': model['predictions'],
            'prediction_coverage': checks,
            'adapter_fields': {k: cfg.get(k) for k in ('peft_type', 'r', 'lora_alpha',
                'lora_dropout', 'target_modules', 'base_model_name_or_path')},
            'current_bytes_match_S1_snapshot': True,
            'historical_execution_identity_proven': False,
            'runtime_replay_required': True,
        }
        print(f'seed{seed}: adapter/config/run hashes PASS; predictions 360/1200/220 PASS', flush=True)
    identity = plan['model_identity']
    base = Path(identity['model_path'])
    report['base_weight_size_inventory'] = {}
    for name, item in identity['base_weights'].items():
        path = base / filename(name)
        need(path.is_file() and path.stat().st_size == item['bytes'], 'Base shard missing/size changed')
        report['base_weight_size_inventory'][name] = {'path': str(path), 'bytes': path.stat().st_size,
            'expected_sha256': item['sha256'], 'content_rehashed_this_step': False}
    for name, h in identity['small_model_files'].items():
        audit.check(base / filename(name), h)
    token_source = read(audit.bound(plan['source_binding']['n1_3_report']))
    expected_packages = dict(identity['packages'])
    expected_packages['numpy'] = config['numpy_version']
    expected_packages['tokenizers'] = token_source['tokenizer']['tokenizers']
    report['environment'] = {}
    for name, expected_version in expected_packages.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = 'NOT_INSTALLED'
        report['environment'][name] = {'current': installed, 'N1_expected': expected_version,
            'match': installed == expected_version}
    report['environment']['python_major_minor'] = {'current':list(sys.version_info[:2]),
        'N1_expected':config['python_major_minor'],
        'match':list(sys.version_info[:2]) == config['python_major_minor']}
    need(all(v['match'] for v in report['environment'].values()), 'Package versions differ from N1; inspect report')
    for item in config['implementation_files'].values():
        audit.bound(item)
    report['historical_engineering_ids'] = config['engineering_trace_ids']
    for item in config['engineering_sources']:
        audit.bound(item)
    report['n2_planned_counts'] = {'new_checkpoints': ['seed42', 'seed43', 'seed45'],
        'condition': 'clean', 'inputs_each': 768, 'new_formal_outputs': 2304,
        'existing_clean_outputs': 1536, 'combined_records': 3840,
        'new_engineering_outputs_planned': 96, 'generated_this_step': 0}
    need(not any(name in sys.modules for name in ('torch','transformers','peft')), 'Unexpected model-library import')
    print('Rechecking all inspected source bytes ...', flush=True)
    audit.recheck()


def self_tests():
    checks = []
    def check(name, ok):
        need(ok, 'Self-test failed: ' + name)
        checks.append(name)
    def rejects(name, fn):
        try:
            fn()
        except (ValueError, KeyError):
            checks.append(name)
        else:
            raise ValueError('Self-test did not reject: ' + name)
    rejects('duplicate_json_keys', lambda: parse('{"a":1,"a":2}'))
    rejects('nonfinite_json', lambda: parse('{"a":NaN}'))
    rejects('duplicate_trace_ids', lambda: index([{'trace_id':'x'}, {'trace_id':'x'}]))
    rejects('unsafe_manifest_path', lambda: filename('../x'))
    check('typed_boolean_not_integer', stable(True) != stable(1))
    ref = {'x': {'protocol_id':'p'}}
    gold = {'x': {'is_valid':False}}
    row = {'trace_id':'x','protocol_id':'p','label':gold['x'],'raw_prediction':'broken json'}
    check('malformed_model_answer_retained', prediction_coverage([row], ref, gold)['rows'] == 1)
    check('empty_model_answer_retained', prediction_coverage([{**row,'raw_prediction':''}],ref,gold)['empty_raw_strings_retained'] == 1)
    rejects('missing_raw_not_repaired',lambda: prediction_coverage([{**row,'raw_prediction':None}],ref,gold))
    rejects('gold_type_mismatch',lambda: prediction_coverage([{**row,'label':{'is_valid':0}}],ref,gold))
    rejects('missing_prediction',lambda: prediction_coverage([],ref,gold))
    keys = {'v': {'pair_id':'p','protocol_id':'p','input_keys':{'named_task':'a','named_rule':'r'}},
            'i': {'pair_id':'p','protocol_id':'p','input_keys':{'named_task':'b','named_rule':'r'}}}
    labels = {'v':{'is_valid':True},'i':{'is_valid':False}}
    check('full_pair_count', capacity(['v','i'],keys,labels)['complete_pairs'] == 1)
    c = capacity(['i'],keys,labels)
    check('invalid_only_no_pairs', c['valid'] == 0 and c['complete_pairs'] == 0)
    detail, selection = n3_coverage({'train':{'t':keys['v']},'dev':{},'test_id':keys},labels)
    check('gold_not_selection_key', selection['exclude_train_and_dev'] == ['i'])
    check('class_count_uses_task_groups',detail['unique_tasks_by_class'] == {'valid':1,'invalid':1})
    with tempfile.TemporaryDirectory(prefix='SYNTHETIC_ONLY_n2n3_') as td:
        p = Path(td) / 'data.txt'; p.write_text('original',encoding='utf-8')
        a = Audit(); a.check(p,sha(p)); p.write_text('changed',encoding='utf-8')
        rejects('source_mutation_detected',a.recheck)
    return {'passed':len(checks),'total':len(checks),'cases':checks,'scope':'constructed only'}


def main():
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--n1-frozen', type=Path)
    ap.add_argument('--n1-run', type=Path)
    ap.add_argument('--s1-inventory', type=Path)
    ap.add_argument('--overlap-dir', type=Path)
    ap.add_argument('--helper-dir', type=Path, default=Path('/root/autodl-tmp'))
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    tests = self_tests()
    print(f"N2/N3 inventory self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    if args.self_test:
        return
    args.root = args.root.resolve()
    need(args.root.is_dir(), 'Project root missing: ' + str(args.root))
    parent = args.root / 'outputs/paper_supplement'
    args.n1_frozen = args.n1_frozen or parent / 'n1_frozen_mwitfq_x'
    args.n1_run = args.n1_run or parent / 'n1_execution_mwitfq_v1'
    args.s1_inventory = args.s1_inventory or parent / 's1_inventory_gg2p0vab/inventory.json'
    args.overlap_dir = args.overlap_dir or parent / 'n1_overlap_t8tnf1lq'
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='n2_n3_inventory_', dir=str(parent)))
    print('Report directory:', out, flush=True)
    audit = Audit()
    report = {'stage':'N2_N3_CPU_source_and_coverage_inventory','version':1,'status':'RUNNING',
        'self_tests':tests,'arguments':{k:str(v) for k,v in vars(args).items()},
        'gpu_inference_run':False,'model_answers_scored':False,'old_results_modified':False,
        'design_frozen':False,'runner_bound':False,'runtime_preflight_run':False,
        'base_content_rehashed_this_step':False,'ready_for_inference':False,
        'training_independence_proven':False,'source_issues':[]}
    audit.check(__file__)
    try:
        main_inventory(args, report, out, audit)
        report['status'] = 'N2_N3_SOURCES_AND_COVERAGE_PASS_NOT_FROZEN'
    except Exception as exc:
        report['status'] = 'CHECKS_INCOMPLETE_DO_NOT_RUN_INFERENCE'
        report['source_issues'].append(type(exc).__name__ + ': ' + str(exc))
        report['traceback'] = traceback.format_exc()
    report['inspected_source_files'] = list(audit.files.values())
    summary = ['=== N2/N3 FIRST-STEP CPU INVENTORY ===','status: '+report['status']]
    if 'n1_data' in report:
        summary += ['N1 frozen inputs: 768 / 96 groups / 384 pairs; saved token records checked.']
    if 'n1_old_clean' in report:
        summary += ['Existing seed44/46 clean: 1536 raw outputs; hashes and scored/raw text match.']
    if 'models' in report:
        summary += [f"S1-bound checkpoint sources checked: {len(report['models'])}/5; historical files: {3*len(report['models'])}/15."]
    for name,v in report.get('n3_capacity',{}).items():
        summary.append('ID '+name+': '+stable(v))
    summary += ['Current adapter bytes are compared to S1 snapshots; historical execution identity remains pending.',
        'No model loaded. New formal outputs: 0. No N3 model-answer scores computed.',
        'Base full hashing, fresh tokenization, independent N2 runner/analysis binding and runtime replay remain pending.',
        '27 non-overlapping ID inputs are invalid-only; not a new OOD test set.']
    summary += ['ISSUE: '+x for x in report['source_issues']]
    summary += ['Saved: '+str(out/'inventory.json')]
    (out/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'summary.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
    print('\n'+'\n'.join(summary),flush=True)
    if report['source_issues']:
        sys.exit(1)


if __name__ == '__main__':
    main()
