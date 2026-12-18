#!/usr/bin/env python3
"""CPU-only preparation of a post-hoc schema sensitivity study; no inference."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile

sys.dont_write_bytecode = True
PLAN_HASH = '8684b91c4a5c2f354e8d3eae7c2d2905911858334dedc65362023f694fc98664'
BUNDLE_SHA = 'd54098c7defe98998e183c5d2d800067205fb850125658df56c9c23b2ecfb29f'
CONDITIONS = ('gemma31b_unadapted', 'gemma31b_sft_seed101',
              'gemma31b_sft_seed102', 'gemma31b_sft_seed103', 'gemma12b_unadapted')
SPLITS = {'test_id': 360, 'test_family_ood': 1200, 'n1_structural': 768}
N1_REL = 'protocol-state-tracking/outputs/paper_supplement/n1_frozen_mwitfq_x'
INSTRUCTION = (
    'Output contract: Return exactly three JSON keys: is_valid (boolean), '
    'state_changes (array), first_invalid_step (positive integer or null). '
    'Each state_changes item has exactly step (positive integer), from (string), to (string). '
    'Start at initial_state; process events in order, numbered from 1. '
    'Record every successful transition, including self-loops, but not an initial-state-only entry. '
    'Stop at the first missing transition and keep only preceding successful records: '
    'is_valid=false and first_invalid_step equals that event number. '
    'If all events succeed, is_valid=true and first_invalid_step=null. '
    'Reaching a terminal state is not required. Output only this JSON object; no markdown or explanation.'
)

def need(ok, message):
    if not ok:
        raise ValueError(message)

def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(obj):
    return hashlib.sha256(stable(obj).encode('utf-8')).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def unique_pairs(items):
    out = {}
    for k, v in items:
        need(k not in out, 'Duplicate JSON key: ' + k)
        out[k] = v
    return out

def loads(text):
    return json.loads(text, object_pairs_hook=unique_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def read(path):
    return loads(Path(path).read_text(encoding='utf-8'))

def jsonl(path):
    rows = []
    with Path(path).open('rb') as f:
        for i, line in enumerate(f, 1):
            need(line.endswith(b'\n') and line.strip(), f'Incomplete/blank JSONL line {path}:{i}')
            row = loads(line.decode('utf-8'))
            need(isinstance(row, dict), f'Non-object row {path}:{i}')
            rows.append(row)
    return rows

def safe_child(root, relative):
    need(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
         'Unsafe relative path: ' + str(relative))
    rel = PurePosixPath(relative)
    need(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe relative path: ' + relative)
    path = Path(root).joinpath(*rel.parts)
    need(not any(p.is_symlink() for p in (path, *path.parents)), 'Linked source: ' + str(path))
    resolved = path.resolve(strict=True)
    resolved.relative_to(Path(root).resolve(strict=True))
    need(resolved.is_file(), 'Not a file: ' + str(path))
    return resolved

def bind(path, expected, bound):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         'Missing/linked source: ' + str(path))
    actual = sha(path)
    need(actual == expected, 'SHA256 mismatch: ' + str(path))
    bound[str(path.resolve())] = actual
    return path

def save(path, obj):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def save_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(stable(row) + '\n')

def make_candidate(row):
    # Construct from gold-free inference inputs only. Never accept assistant messages.
    allowed = {'trace_id', 'protocol_id', 'pair_id', 'source_group', 'actual_length', 'messages', 'split'}
    need(set(row) == allowed, 'N1 input keys differ; preserve source and review')
    need(row['split'] == 'N1_STRUCTURAL_CONFIRMATION', 'Unexpected original N1 split label')
    messages = row['messages']
    need([m.get('role') for m in messages] == ['system', 'user'], 'Input must be system/user only')
    need(all(set(m) == {'role', 'content'} and isinstance(m['content'], str) and m['content']
             for m in messages), 'Unexpected message structure')
    need(INSTRUCTION not in messages[1]['content'], 'Schema instruction already present')
    return {k: row[k] for k in row if k != 'messages'} | {
        'messages': [dict(messages[0]), {'role': 'user', 'content': messages[1]['content'] + '\n\n' + INSTRUCTION}]}

def validate_data(inputs, refs, groups):
    need(len(inputs) == len(refs) == 768 and len(groups) == 96, 'Expected 768 inputs/96 groups')
    ids = [r['trace_id'] for r in inputs]
    need(len(set(ids)) == 768 and ids == [r['trace_id'] for r in refs], 'N1 IDs/order differ')
    pairs = defaultdict(list)
    for row, ref in zip(inputs, refs):
        make_candidate(row)
        for key in ('trace_id', 'protocol_id', 'pair_id', 'actual_length', 'source_group'):
            need(row[key] == ref[key], 'Reference identity mismatch: ' + key)
        need(type(ref['gold']['is_valid']) is bool, 'Invalid gold class')
        pairs[row['pair_id']].append((row['protocol_id'], ref['gold']['is_valid']))
    need(Counter(r['actual_length'] for r in inputs) == {4: 384, 8: 384}, 'Lengths differ')
    need(len(pairs) == 384 and all(len(v) == 2 and len({x[0] for x in v}) == 1
         and {x[1] for x in v} == {True, False} for v in pairs.values()), 'Pairs differ')
    byid = {r['trace_id']: r for r in inputs}
    seen = set()
    for g in groups:
        tids = g['trace_ids']
        need(len(tids) == len(set(tids)) == 8 and not seen.intersection(tids), 'Group duplicate/missing IDs')
        need(all(t in byid and byid[t]['protocol_id'] == g['protocol_id'] for t in tids), 'Group identity mismatch')
        seen.update(tids)
    strata = Counter(g['stratum'] for g in groups)
    need(seen == set(ids) and len({g['protocol_id'] for g in groups}) == 96
         and len(strata) == 3 and set(strata.values()) == {32}, 'Strata differ')
    return dict(strata)

def classify_text(text):
    info = {'contains_code_fence': isinstance(text, str) and '```' in text,
            'whole_text_json_object': False, 'top_level_keys': [], 'json_parse_error': None}
    if text is None:
        info['json_parse_error'] = 'missing'
        return info
    need(isinstance(text, str), 'Scoring text must be string or null')
    try:
        obj = loads(text)
        if isinstance(obj, dict):
            info['whole_text_json_object'] = True
            info['top_level_keys'] = sorted(obj)
        else:
            info['json_parse_error'] = 'non_object'
    except (ValueError, TypeError) as e:
        info['json_parse_error'] = type(e).__name__
    return info

def verify_old(run, ids, bound):
    ad = run / 'analysis'
    receipt_path = ad / 'analysis_complete.json'
    receipt = read(receipt_path)
    bound[str(receipt_path.resolve())] = sha(receipt_path)
    need(receipt['status'] == 'R1_FORMAL_ANALYSIS_COMPLETE' and receipt['plan_hash'] == PLAN_HASH
         and receipt['n_output_rows'] == 10080 and receipt['n_output_items'] == 13,
         'R1 completion receipt differs')
    a = read(bind(ad / 'analysis.json', receipt['analysis_json_sha256'], bound))
    bind(ad / 'summary.txt', receipt['summary_txt_sha256'], bound)
    manifest = read(bind(run / 'outputs_manifest.json', receipt['outputs_manifest_sha256'], bound))
    for k in ('plan_hash', 'analysis_binding_sha256', 'evaluation_binding_sha256'):
        need(a[k] == receipt[k] == manifest[k], 'Old binding identity differs: ' + k)
    expected_jobs = [(c, s) for c in CONDITIONS for s in SPLITS if not(c.startswith('gemma12b') and s != 'n1_structural')]
    need([(x['condition_id'], x['split']) for x in manifest['items']] == expected_jobs,
         'Old 13-job coverage/order differs')
    n1raw = {}
    for item in manifest['items']:
        rp = bind(safe_child(run, item['path']), item['sha256'], bound)
        jp = bind(rp.parent / 'job_binding.json', item['job_binding_sha256'], bound)
        cp = bind(rp.parent / 'job_complete.json', item['job_complete_sha256'], bound)
        job, done = read(jp), read(cp)
        need(item['rows'] == SPLITS[item['split']], 'Old shard denominator differs')
        need(done['status'] == 'R1_RAW_GENERATION_JOB_COMPLETE'
             and done['binding_sha256'] == item['job_binding_sha256']
             and done['raw_outputs_sha256'] == item['sha256']
             and done['row_count'] == done['formal_outputs'] == item['rows'], 'Old job completion differs')
        for k in ('condition_id', 'split'):
            need(done[k] == job[k] == item[k], 'Old job identity differs')
        need(job['plan_hash'] == PLAN_HASH and job['analysis_binding_sha256'] == a['analysis_binding_sha256']
             and job['evaluation_binding_sha256'] == a['evaluation_binding_sha256'], 'Old job binding differs')
        rows = jsonl(rp)
        need(len(rows) == item['rows'] and len({r['trace_id'] for r in rows}) == item['rows'], 'Raw row count/IDs differ')
        need(all(r['condition_id'] == item['condition_id'] and r['split'] == item['split']
             and r['status'] in ('generated', 'generation_error') for r in rows), 'Raw condition/status differs')
        if item['split'] == 'n1_structural':
            need([r['trace_id'] for r in rows] == ids, 'Old N1 order differs')
            n1raw[item['condition_id']] = rows
    # Hash all thirteen scored-detail files, not just the five being diagnosed.
    need(len(receipt['detail_files_sha256']) == 13, 'Expected thirteen original detail files')
    for name, expected in receipt['detail_files_sha256'].items():
        bind(safe_child(ad / 'details', name), expected, bound)
    diagnostics, diagnostic_rows = {}, []
    for condition in CONDITIONS:
        rows = jsonl(ad / 'details' / (condition + '__n1_structural.jsonl'))
        need([r['trace_id'] for r in rows] == ids, 'Detail N1 order differs')
        count, key_patterns = Counter(), Counter()
        for row, raw in zip(rows, n1raw[condition]):
            for key in raw:
                if key != 'schema_version' and key not in ('condition_id', 'split'):
                    need(row[key] == raw[key], 'Raw/detail mismatch: ' + key)
            text = row['prediction_boundary']['scoring_text']
            info = classify_text(text)
            key_patterns[','.join(info['top_level_keys']) or '(not a whole JSON object)'] += 1
            count['rows'] += 1
            count['contains_code_fence'] += int(info['contains_code_fence'])
            count['whole_text_json_object'] += int(info['whole_text_json_object'])
            for name in ('json_syntax_valid', 'typed_schema_valid', 'internally_consistent', 'unscored_validity'):
                count[name] += int(bool(row['strict'][name]))
            count['token_limit_hits'] += int(row['token_limit_hit'])
            count['generation_errors'] += int(row['status'] == 'generation_error')
            diagnostic_rows.append({'condition_id': condition, 'trace_id': row['trace_id'], **info})
        metrics = a['conditions'][condition]['n1_structural']
        for metric, key in [('json_syntax','json_syntax_valid'), ('typed_schema','typed_schema_valid'),
                            ('internal_consistency','internally_consistent'), ('unscored_validity','unscored_validity'),
                            ('token_limit_hits','token_limit_hits')]:
            need(metrics[metric]['denominator'] == 768 and metrics[metric]['numerator'] == count[key],
                 'Old detail/analysis diagnostic mismatch: ' + metric)
        diagnostics[condition] = {'counts': dict(count), 'whole_json_key_patterns': dict(key_patterns)}
        print('[old N1 verified]', condition, '768/768', flush=True)
    return a, diagnostics, diagnostic_rows

def token_check(analysis, original, candidates, out, bound):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['USE_HUB_KERNELS'] = '0'
    spec = analysis['prediction_boundary']
    need(spec['version'] == 'R1_SINGLE_TERMINAL_EOS_BOUNDARY_V1'
         and digest(spec) == analysis['prediction_boundary_spec_sha256'], 'Old tokenizer boundary spec differs')
    folders = {}
    for family in ('gemma31b', 'gemma12b'):
        entry = spec['models'][family]
        folder = Path(entry['path']).resolve(strict=True)
        for name, expected in entry['files_sha256'].items():
            bind(safe_child(folder, name), expected, bound)
        folders[family] = folder
    from transformers import AutoTokenizer
    result = {}
    for family, folder in folders.items():
        tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
        need(tok.get_chat_template() == (folder / 'chat_template.jinja').read_text(encoding='utf-8'), 'Chat template differs')
        records = []
        for old, row in zip(original, candidates):
            msgs = row['messages']
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = list(tok(text, add_special_tokens=False, truncation=False)['input_ids'])
            direct = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=False, truncation=False))
            base = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            need(ids == direct and ids and ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1,
                 'Token path/BOS mismatch')
            need(text == base + '<|turn>model\n<|channel>thought\n<channel|>', 'Non-thinking prefix differs')
            records.append({'trace_id': row['trace_id'], 'protocol_id': row['protocol_id'],
                'pair_id': row['pair_id'], 'messages_sha256': digest(msgs),
                'original_messages_sha256': digest(old['messages']),
                'prompt': text, 'prompt_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                'input_ids': ids, 'input_ids_sha256': digest(ids), 'prompt_tokens': len(ids)})
        lengths = [r['prompt_tokens'] for r in records]
        result[family] = {'rows': len(records), 'min_prompt_tokens': min(lengths),
            'max_prompt_tokens': max(lengths), 'over_512': sum(x > 512 for x in lengths),
            'truncation': False, 'assistant_gold_passed_to_template': False,
            'tokenizer_path': str(folder), 'files_sha256': spec['models'][family]['files_sha256']}
        save_jsonl(out / (family + '_prompt_tokens.jsonl'), records)
        print('[tokenizer]', family, result[family], flush=True)
    return result

def self_test():
    checks = 0
    def ok(value):
        nonlocal checks
        need(value, 'Constructed self-test failed'); checks += 1
    def rejects(fn):
        try: fn()
        except (ValueError, FileNotFoundError, KeyError): return True
        return False
    row = {'trace_id':'t','protocol_id':'p','pair_id':'q','actual_length':4,'source_group':0,
           'split':'N1_STRUCTURAL_CONFIRMATION',
           'messages':[{'role':'system','content':'JSON only'},{'role':'user','content':'rules/events'}]}
    before = stable(row)
    candidate = make_candidate(row)
    ok(stable(row) == before)
    ok(candidate['messages'][0] == row['messages'][0])
    ok(candidate['messages'][1]['content'] == 'rules/events\n\n' + INSTRUCTION)
    ok(rejects(lambda: make_candidate(row | {'gold':{'secret':1}})))
    ok(rejects(lambda: make_candidate(row | {'messages':row['messages']+[{'role':'assistant','content':'gold'}]})))
    ok(rejects(lambda: make_candidate(candidate)))
    ok(classify_text('```json\n{"valid":true}\n```')['whole_text_json_object'] is False)
    ok(classify_text('{"valid":true,"trajectory":[]}')['top_level_keys'] == ['trajectory','valid'])
    ok(classify_text('{"x":1,"x":2}')['whole_text_json_object'] is False)
    ok(classify_text('{"x":NaN}')['whole_text_json_object'] is False)
    ok(classify_text(None)['json_parse_error'] == 'missing')
    with tempfile.TemporaryDirectory(prefix='r1s01_constructed_') as td:
        root = Path(td)
        for text in ('../escape','/absolute','C:/absolute','a\\b'):
            ok(rejects(lambda text=text: safe_child(root, text)))
        p = root/'partial.jsonl'; p.write_bytes(b'{"a":1}')
        ok(rejects(lambda: jsonl(p)))
        ok(rejects(lambda: bind(p, '0'*64, {})))
    print(f'R1S01 self-tests: {checks}/{checks} PASS (constructed CPU cases only)', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--migration-dir', type=Path, default=Path('./experiment_workspace/revision_data_v1'))
    parser.add_argument('--run-dir', type=Path, default=Path('./experiment_workspace/r1_formal_outputs_v1'))
    parser.add_argument('--output-parent', type=Path, default=Path(os.environ.get('EXPERIMENT_ROOT', './experiment_workspace')))
    args = parser.parse_args()
    self_test()
    if args.self_test: return
    data, run = args.migration_dir.resolve(strict=True), args.run_dir.resolve(strict=True)
    parent = args.output_parent.resolve(strict=True)
    need(parent.is_dir(), 'Output parent missing')
    out = Path(tempfile.mkdtemp(prefix='r1s01_schema_prepare_', dir=parent))
    print('Report directory:', out, flush=True)
    bound = {}
    try:
        receipt = read(data/'migration_complete.json')
        need(receipt['status'] == 'R0_09_DATA_MIGRATION_PASS' and receipt['bundle_sha256'] == BUNDLE_SHA,
             'Migration identity differs')
        manifest = read(data/'migration_manifest.json')
        for name in ('migration_complete.json','migration_manifest.json'):
            bound[str((data/name).resolve())] = sha(data/name)
        wanted = [N1_REL+'/'+name for name in ('inputs.jsonl','references.jsonl','protocol_groups.json')]
        entries = {e['path']: e for e in manifest['files']}
        paths = {rel.rsplit('/',1)[1]: bind(safe_child(data,rel),entries[rel]['sha256'],bound) for rel in wanted}
        inputs, refs, groups = jsonl(paths['inputs.jsonl']), jsonl(paths['references.jsonl']), read(paths['protocol_groups.json'])
        strata = validate_data(inputs,refs,groups)
        ids = [r['trace_id'] for r in inputs]
        analysis, audit, audit_rows = verify_old(run,ids,bound)
        candidates = [make_candidate(r) for r in inputs]
        save(out/'old_n1_format_audit.json',audit)
        save_jsonl(out/'old_n1_format_audit_rows.jsonl',audit_rows)
        save_jsonl(out/'candidate_inputs.jsonl',candidates)
        for name in ('references.jsonl','protocol_groups.json'):
            with (out/name).open('xb') as f: f.write(paths[name].read_bytes())
        with (out/'schema_instruction.txt').open('x',encoding='utf-8',newline='\n') as f: f.write(INSTRUCTION+'\n')
        tokens = token_check(analysis,inputs,candidates,out,bound)
        flags = sum(v['over_512'] for v in tokens.values())
        status = 'R1S01_SCHEMA_INPUTS_AND_TOKENS_READY_RUNNER_PENDING' if flags == 0 else 'R1S01_PROMPT_CAP_REVIEW_REQUIRED'
        report = {'status':status,'created_utc':datetime.now(timezone.utc).isoformat(),
            'study_type':'Post-hoc schema-explicit sensitivity after observing R1 outcomes; not an independent confirmation',
            'old_plan_hash':PLAN_HASH,'old_run_dir':str(run),'conditions':list(CONDITIONS),
            'inputs':768,'protocols':96,'pairs':384,'strata':strata,'planned_new_outputs':3840,
            'changed_variable':'Append identical output contract to user message for every condition',
            'unchanged_requested':['all inputs and order','references','checkpoints','NF4/BF16','non-thinking',
                'greedy decoding','512 new tokens','original strict and semantic scorers','single terminal EOS boundary'],
            'prompt_cap':512,'max_new_tokens':512,'tokenization':tokens,
            'old_n1_diagnostics':audit,'model_weights_loaded':False,'new_predictions':0,'training':False,
            'old_results_modified':False,'runner_bound':False,'ready_for_inference':False,
            'next':'Bind a separate executable runner and paired descriptive analysis to these candidates; never point the old formal release at them.',
            'source_files_sha256':bound,'script_sha256':sha(__file__)}
        for path, expected in bound.items(): need(sha(path)==expected,'Source changed during preparation: '+path)
        save(out/'preparation_report.json',report)
        save(out/'proposed_analysis.json',{
            'status':'PROPOSED_NOT_EXECUTABLE_BOUND','post_hoc':True,
            'unit':'96 protocols; 3 strata of 32; same rows and draws across conditions',
            'report_metrics':['StrictEM','SemV','SemR','SemJ','typed_schema','internal_consistency',
                'FR','FA','strict_and_semantic_unscored_separately','budget_hits','joint_errors'],
            'paired_comparisons':['within-checkpoint schema-explicit minus original prompt',
                'mean of three fixed 31B SFT checkpoints minus unadapted31B under schema-explicit prompt'],
            'intervals':'Descriptive approximate 95% protocol-stratified paired bootstrap; shared 50000 draws; seed2026120601; no confirmatory significance claims',
            'failures':'Keep all denominator rows; resumable technical failures only under an outcome-independent policy fixed before new inference',
            'old_primary_result':'Retained unchanged; no replacing or renaming old primary estimand',
            'model_population':'Fixed checkpoints only; no new-seed inference',
            'formal_new_outputs_generated':0})
        lines=['=== R1S.01 SCHEMA SENSITIVITY PREPARATION ===','status: '+status,
               'Old R1 receipts/shards/details: 13 jobs / 10080 rows verified.',
               'Candidates: 768 inputs / 96 protocols / 384 pairs; same IDs/order; references separate.',
               'Planned sensitivity: 5 conditions x 768 = 3840 NEW outputs; no new training.']
        for family,t in tokens.items(): lines.append(f"{family}: max_prompt={t['max_prompt_tokens']} over512={t['over_512']} truncation=False")
        for condition,a in audit.items():
            c=a['counts'];lines.append(f"{condition}: fenced={c['contains_code_fence']}/768 schema={c['typed_schema_valid']}/768 budget_hits={c['token_limit_hits']}/768")
        lines += ['Post-hoc sensitivity; original results preserved. GPU/weights/training/new predictions: NONE.',
                  'Runner/analysis executable binding: NEXT. Do not reuse the old evaluation command for new prompts.',
                  'Saved: '+str(out/'preparation_report.json')]
        with (out/'summary.txt').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
        save(out/'preparation_complete.json',{'status':status,'ready_for_inference':False,
            'new_predictions':0,'files_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}})
        print('\n'.join(lines),flush=True)
    except Exception as exc:
        save(out/'preparation_error.json',{'status':'R1S01_PREPARATION_STOPPED','error_type':type(exc).__name__,
            'error':str(exc),'new_predictions':0,'old_files_modified':False})
        print('Stopped; preserve report:',out/'preparation_error.json',flush=True)
        raise

if __name__ == '__main__':
    main()
