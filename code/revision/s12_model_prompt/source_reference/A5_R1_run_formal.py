#!/usr/bin/env python3
"""Fail-closed R1 orchestration for the frozen 31B/12B study.

CPU-only operations (verify, manifest, analyze dispatch) do not load CUDA models.
GPU operations require their own explicit CLI flag and a hash-bound, authorized
formal_run_binding.json. Training remains one-seed-per-process in the dedicated
trainer. This controller starts at the final bound-release stage; it never edits
the scientific plan or creates permission implicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

PLAN_HASH = '8684b91c4a5c2f354e8d3eae7c2d2905911858334dedc65362023f694fc98664'
ROOT = Path(os.environ.get('EXPERIMENT_ROOT', './experiment_workspace'))
ENV = ROOT / 'revision_env_v1'
PLAN_DIR = ROOT / 'r0_11_primary_plan_tnsu_9ap'
F_RUN = ROOT / 'r0_12f_training_9dmnpvsm'
TRAINER_DEFAULT = ROOT / 'A5_R1_formal_trainer.py'
ANALYZER_DEFAULT = ROOT / 'A5_R1_analyze_formal.py'
EVALUATOR_DEFAULT = ROOT / 'r013_inference_runtime.py'
JOBS = tuple((c, s) for c in ('gemma31b_unadapted', 'gemma31b_sft_seed101',
    'gemma31b_sft_seed102', 'gemma31b_sft_seed103')
    for s in ('test_id', 'test_family_ood', 'n1_structural')) + (('gemma12b_unadapted', 'n1_structural'),)
COUNTS = {'test_id': 360, 'test_family_ood': 1200, 'n1_structural': 768}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def require_operator_authorization(value, action):
    need(value is True, action + ' requires explicit --authorize-formal-run')


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            need(k not in out, 'Duplicate JSON key: ' + str(k))
            out[k] = v
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Non-finite JSON: ' + x)))


def read_jsonl(path):
    rows = []
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line, object_pairs_hook=unique,
                    parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Non-finite JSON: ' + x)))
            except Exception as e:
                raise RuntimeError(f'Invalid JSONL at {path}:{number}: {e}') from e
            need(isinstance(value, dict), f'Expected object at {path}:{number}')
            rows.append(value)
    return rows


def import_file(name, path):
    path = Path(path).resolve(strict=True)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         'Unsafe/missing source: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def release_paths(release):
    out = {}
    for role in ('training_binding', 'analysis_binding', 'evaluation_binding'):
        path = Path(release[role + '_path']).resolve(strict=True)
        need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
             'Unsafe release input: ' + role)
        receipt_path = Path(release[role + '_receipt_path']).resolve(strict=True)
        need(receipt_path.is_file() and not any(p.is_symlink() for p in (receipt_path, *receipt_path.parents)),
             'Unsafe release completion receipt: ' + role)
        out[role] = path
        out[role + '_receipt'] = receipt_path
    return out


def verify_release(binding_path, trainer_path=TRAINER_DEFAULT):
    """Verify the explicit combined authorization and every source/receipt hash."""
    binding_path = Path(binding_path).resolve(strict=True)
    need(binding_path.name == 'formal_run_binding.json'
         and not any(p.is_symlink() for p in (binding_path, *binding_path.parents)),
         'Combined release binding must be a regular formal_run_binding.json')
    release = read(binding_path)
    receipt_path = binding_path.parent / 'formal_run_binding_complete.json'
    need(receipt_path.is_file() and not receipt_path.is_symlink(),
         'Combined release completion receipt missing')
    receipt = read(receipt_path)
    need(release.get('format') == 'R1_FORMAL_RUN_BINDING_V1'
         and release.get('status') == 'R1_FORMAL_IMPLEMENTATION_BOUND_RUN_PENDING'
         and release.get('plan_hash') == PLAN_HASH,
         'Combined release status/plan hash mismatch')
    need(release.get('formal_training_authorized') is True
         and release.get('formal_outputs_authorized') is True,
         'Formal authorization is not explicitly present in the combined release')
    need(receipt.get('status') == release['status'] and receipt.get('plan_hash') == PLAN_HASH
         and receipt.get('formal_run_binding_sha256') == sha(binding_path)
         and receipt.get('formal_training_authorized') is True
         and receipt.get('formal_outputs_authorized') is True
         and receipt.get('formal_training_started') is False
         and receipt.get('formal_outputs_generated') == 0,
         'Combined release receipt does not authenticate a zero-output authorized binding')
    paths = release_paths(release)
    trainer_path = Path(trainer_path).resolve(strict=True)
    need(release.get('trainer_sha256') == sha(trainer_path), 'Trainer source hash changed')
    for role in ('training_binding', 'analysis_binding', 'evaluation_binding'):
        path = paths[role]
        need(release.get(role + '_sha256') == sha(path), role + ' bytes changed')
        receipt_file = paths[role + '_receipt']
        need(release.get(role + '_receipt_sha256') == sha(receipt_file), role + ' receipt changed')
        rec = read(receipt_file)
        need(rec.get('plan_hash') == PLAN_HASH and rec.get('formal_outputs', 0) == 0,
             role + ' is not a frozen no-output artifact')
    implementation = release.get('implementation_sha256')
    need(isinstance(implementation, dict) and implementation, 'Release implementation map missing')
    controller_path = Path(__file__).resolve(strict=True)
    controller_sha = sha(controller_path)
    need(release.get('controller_path') == str(controller_path)
         and release.get('controller_sha256') == controller_sha
         and implementation.get(str(controller_path)) == controller_sha,
         'Current controller source is not the exact release-bound implementation')
    for p, digest in implementation.items():
        path = Path(p)
        need(path.is_absolute() and path.is_file()
             and not any(q.is_symlink() for q in (path, *path.parents))
             and sha(path) == digest,
             'Bound implementation file changed/unsafe: ' + str(path))
    # Delegate the deeper semantic contracts to the trainer's release verifier.
    trainer = import_file('_r1_controller_bound_trainer', trainer_path)
    trainer.verify_release_binding(release, paths['training_binding'], sha(trainer_path))
    return binding_path, release, paths


def verify_capacity_set(release, inference, evaluator_path=EVALUATOR_DEFAULT):
    records = release.get('generation_capacity_receipts')
    need(isinstance(records, dict) and set(records) == {'gemma31b', 'gemma12b'},
         'Release must bind separate 31B and 12B generation-capacity receipts')
    verified = {}
    for family in ('gemma31b', 'gemma12b'):
        item = records[family]
        need(isinstance(item, dict) and set(item) >= {'path', 'sha256'},
             'Malformed ' + family + ' capacity binding')
        path = Path(item['path']).resolve(strict=True)
        need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
             and sha(path) == item['sha256'], family + ' capacity receipt bytes changed')
        receipt = read(path)
        need(receipt.get('format') == 'R1_GENERATION_CAPACITY_RECEIPT_V1'
             and receipt.get('status') == 'R1_GENERATION_CAPACITY_PASS'
             and receipt.get('model_family') == family
             and receipt.get('prompt_tokens') == 512
             and receipt.get('max_new_tokens') == 512
             and receipt.get('forced_new_tokens') == 512
             and receipt.get('generated_tokens') == 512,
             family + ' capacity receipt does not prove the frozen 512+512 envelope')
        need(item.get('model_identity_sha256') == receipt.get('model_identity_sha256')
             and item.get('model_repository') == receipt.get('model_repository')
             and item.get('model_revision') == receipt.get('model_revision')
             and item.get('inference_runtime_sha256') == sha(evaluator_path)
             and receipt.get('inference_runtime_sha256') == sha(evaluator_path),
             family + ' capacity identity metadata differs from its release binding')
        verified[family] = {'path': path, 'sha256': item['sha256'], 'receipt': receipt}
    return verified


def verify_zero_output_state(run_dir):
    root = Path(run_dir)
    if not root.exists():
        return {'existing_jobs': 0, 'existing_rows': 0, 'raw_rows_present': 0, 'partial_shards': 0}
    need(root.is_dir() and not root.is_symlink(), 'Formal output root must be a plain directory')
    rows = 0
    completed = 0
    raw_rows = 0
    partial = 0
    seen_jobs = set()
    seen_shards = set()
    for p in root.rglob('job_complete.json'):
        need(not any(q.is_symlink() for q in (p, *p.parents)), 'Job completion receipt path is linked')
        p.resolve(strict=True).relative_to(root.resolve(strict=True))
        r = read(p)
        need(r.get('status') == 'R1_RAW_GENERATION_JOB_COMPLETE'
             and type(r.get('row_count')) is int and r['row_count'] > 0,
             'Existing job completion receipt malformed')
        job_key = (p.parent.parent.name, p.parent.name)
        need(job_key in JOBS and job_key not in seen_jobs, 'Unknown or duplicate completed formal job')
        seen_jobs.add(job_key)
        raw_file = p.with_name('raw_outputs.jsonl')
        need(raw_file.is_file() and not raw_file.is_symlink()
             and sha(raw_file) == r.get('raw_outputs_sha256')
             and len(raw_file.read_bytes().splitlines()) == r['row_count'],
             'Completion receipt does not match its raw output shard')
        need(r.get('condition_id') == job_key[0] and r.get('split') == job_key[1]
             and r.get('formal_outputs') == r['row_count'],
             'Completion receipt job identity/count differs')
        completed += 1
        rows += r['row_count']
    for raw_path in root.rglob('raw_outputs.jsonl'):
        need(raw_path.is_file() and not any(q.is_symlink() for q in (raw_path, *raw_path.parents)),
             'Raw output shard is linked/non-regular')
        raw_path.resolve(strict=True).relative_to(root.resolve(strict=True))
        job_key = (raw_path.parent.parent.name, raw_path.parent.name)
        need(job_key in JOBS and job_key not in seen_shards, 'Unknown or duplicate raw output shard')
        seen_shards.add(job_key)
        data = raw_path.read_bytes()
        count = len(data.splitlines())
        raw_rows += count
        if not raw_path.with_name('job_complete.json').exists():
            partial += 1
        if count and not data.endswith(b'\n'):
            raise RuntimeError('Partial JSONL row found; preserve and diagnose before continuing')
    need(seen_jobs <= seen_shards, 'Completion receipt is missing its raw shard')
    need(completed <= 13 and rows <= 10080, 'Output root exceeds frozen job/output totals')
    need(raw_rows <= 10080, 'Raw shard rows exceed the frozen native-output total')
    return {'existing_jobs': completed, 'existing_rows': rows,
            'raw_rows_present': raw_rows, 'partial_shards': partial}


def cpu_preflight(binding_path, run_dir, trainer_path=TRAINER_DEFAULT,
                  evaluator_path=EVALUATOR_DEFAULT, analyzer_path=ANALYZER_DEFAULT):
    path, release, bound = verify_release(binding_path, trainer_path)
    for role, source_path in (('evaluator', evaluator_path), ('analyzer', analyzer_path)):
        p = Path(source_path).resolve(strict=True)
        need(release.get(role + '_sha256') == sha(p), role + ' source hash changed')
    capacities = verify_capacity_set(release,
        import_file('_r1_controller_inference_capacity', evaluator_path), evaluator_path)
    state = verify_zero_output_state(run_dir)
    return {'status': 'R1_CPU_PREFLIGHT_PASS', 'plan_hash': PLAN_HASH,
            'release_binding_sha256': sha(path), 'formal_authorized': True,
            'no_model_loaded': True, 'output_state': state,
            'capacity_receipts': {k: v['sha256'] for k, v in capacities.items()},
            'planned_jobs': len(JOBS), 'planned_native_outputs': sum(COUNTS[s] for _, s in JOBS)}


def load_gpu_context(evaluator_path=EVALUATOR_DEFAULT):
    """Create bound R0.12F helper context; called only inside explicit GPU modes."""
    need(sys.platform == 'linux', 'GPU jobs run only on the bound Linux server')
    need(Path(sys.prefix).resolve() == ENV.resolve(strict=True),
         'GPU jobs require ./experiment_workspace/revision_env_v1')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    runtime = import_file('_r1_controller_inference', evaluator_path)
    engine = import_file('_r1_controller_engine', ROOT / 'A5_R0_12F_runtime.py')
    policy = import_file('_r1_controller_policy', ROOT / 'A5_R0_12E_worker.py')
    evidence = import_file('_r1_controller_evidence', ROOT / 'A5_R0_12_evidence.py')
    ctx = evidence.load_bound_plan(PLAN_DIR)
    f_binding = read(F_RUN / 'runtime_binding.json')
    f_report = read(F_RUN / 'report.json')
    ctx['f_binding'] = f_binding
    ctx['f_report'] = f_report
    return runtime, engine, policy, evidence, ctx, f_report


def run_capacity_probe(family, output_dir, evaluator_path=EVALUATOR_DEFAULT,
                       model12_dir=ROOT / 'models/gemma-4-12B-it-43c9d014',
                       report12=ROOT / 'r0_05_gemma12b_6lf3m9_c/report.json'):
    """Engineering-only GPU probe. Explicit mode; does not require formal release."""
    need(family in ('gemma31b', 'gemma12b'), 'Unknown model family')
    need(sys.platform == 'linux' and Path(sys.prefix).resolve() == ENV.resolve(strict=True),
         'Capacity probe requires the bound Linux revision environment')
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (None, ':4096:8'),
         'Unexpected cuBLAS workspace setting')
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    runtime, engine, policy, _, ctx, _ = load_gpu_context(evaluator_path)
    lock_path = ROOT / '.r0_05_gpu.lock'
    need(not any(p.is_symlink() for p in (lock_path, *lock_path.parents)), 'GPU lock path is linked')
    import fcntl
    Path(output_dir).parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a', encoding='utf-8') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('GPU is in use by another training/evaluation job') from e
        if family == 'gemma31b':
            bound_hash = ctx['f_binding'].get('capacity_prompt_sha256')
            candidates = [p for p in F_RUN.rglob('*.json') if p.is_file()
                          and not p.is_symlink() and sha(p) == bound_hash]
            need(len(candidates) == 1,
                 'Could not uniquely locate the R0.12F-bound artificial capacity prompt')
            prompt = candidates[0]
            result, _ = runtime.run_31b_capacity_probe(engine, policy, ctx, prompt, output_dir)
        else:
            result, _ = runtime.run_12b_capacity_probe(policy, model12_dir, report12,
                ROOT / 'A5_R0_05_gemma12b_preflight.py', output_dir)
        return result


def resolve_token_path(root, model, split):
    path = Path(root) / model / (split + '_token_checks.jsonl')
    need(path.is_file() and not path.is_symlink(),
         'Missing model token check file: ' + str(path))
    return path


def load_eval_sources(migration_dir, split, n1_inputs=None, analyzer_path=ANALYZER_DEFAULT):
    # Import the bound analyzer only to reuse its frozen path discovery and strict
    # JSONL parser. Gold-bearing rows never cross the prompt-only helper boundary.
    analyzer = import_file('_r1_controller_analyzer_sources', analyzer_path)
    paths = analyzer.find_data_paths(Path(migration_dir))
    if split == 'n1_structural':
        candidate = Path(n1_inputs) if n1_inputs else paths['n1_structural'].parent / 'inputs.jsonl'
        need(candidate.is_file() and not candidate.is_symlink(),
             'Missing N1 prompt-only inputs.jsonl; pass --n1-inputs explicitly')
        rows = analyzer.read_jsonl(candidate)
        source_path = candidate
    else:
        rows = analyzer.read_jsonl(paths[split])
        source_path = paths[split]
    need(len(rows) == COUNTS[split], 'Source row count differs from frozen split denominator')
    return rows, source_path.resolve(strict=True)


def model_paths(family):
    if family == 'gemma31b':
        return ROOT / 'models/gemma-4-31B-it-842da379'
    return ROOT / 'models/gemma-4-12B-it-43c9d014'


def make_job_binding(runtime, release, analysis, f_binding, capacity, condition, split,
                     inputs, training_run=None, engine=None, model12_dir=None, report12=None):
    evidence = {
        'f_preflight_receipt_sha256': sha(F_RUN / 'preflight_complete.json'),
        'f_preflight_binding_sha256': sha(F_RUN / 'runtime_binding.json'),
        'numerical_policy_amendment_sha256': f_binding['numerical_policy_amendment_sha256'],
        'implementation_sha256': release['implementation_sha256'],
        'analyzer_contract_sha256': runtime.RAW_SCHEMA_SHA256,
        'source_guard_sha256': analysis['source_guard_file_sha256'],
        'analysis_binding_sha256': release['analysis_binding_sha256'],
        'evaluation_binding_sha256': release['evaluation_binding_sha256'],
    }
    family = 'gemma31b' if condition.startswith('gemma31b_') else 'gemma12b'
    cap = release['generation_capacity_receipts'][family]
    need(sha(cap['path']) == cap['sha256'] == capacity['sha256'], 'Capacity receipt hash differs')
    if family == 'gemma31b':
        weight_hashes = read(F_RUN / 'report.json')['weight_hashes_before']
        base_id = runtime.object_sha(weight_hashes)
        seed = 101 if condition == 'gemma31b_unadapted' else int(condition.removeprefix('gemma31b_sft_seed'))
        adapter_dir = None; training_receipt_path = None
        adapter_hash = config_hash = training_hash = checkpoint_hash = None
        if condition == 'gemma31b_unadapted':
            need(training_run is None, 'Unadapted baseline must not receive an SFT run directory')
        if condition != 'gemma31b_unadapted':
            need(training_run is not None, 'SFT job requires its completed per-seed training directory')
            training_run = Path(training_run).resolve(strict=True)
            adapter_dir = training_run / 'checkpoints/update_0612/adapter'
            training_receipt_path = training_run / 'training_complete.json'
            checkpoint_path = adapter_dir.parent / 'checkpoint_complete.json'
            adapter_hash = sha(adapter_dir / 'adapter_model.safetensors')
            config_hash = sha(adapter_dir / 'adapter_config.json')
            training_hash = sha(training_receipt_path)
            checkpoint_hash = sha(checkpoint_path)
        adapter_artifacts = {'adapter_model_sha256': adapter_hash,
            'adapter_config_sha256': config_hash, 'training_receipt_sha256': training_hash,
            'checkpoint_receipt_sha256': checkpoint_hash}
        model_id = runtime.object_sha({'condition_id': condition,
            'repository': runtime.GEMMA31B_REPO, 'revision': runtime.GEMMA31B_REVISION,
            'base_weight_hashes': weight_hashes, 'adapter_artifacts': adapter_artifacts})
        binding = runtime.make_job_binding(condition_id=condition, split=split,
            eos_token_ids=list(runtime.EOS_31B), inputs=inputs, evidence=evidence,
            model_identity_sha256=model_id, base_model_identity_sha256=base_id,
            model_generation_capacity_sha256=cap['sha256'], adapter_model_sha256=adapter_hash,
            adapter_config_sha256=config_hash, training_receipt_sha256=training_hash,
            checkpoint_receipt_sha256=checkpoint_hash)
        runtime.verify_31b_training_artifacts(engine, condition, seed, adapter_dir,
            training_receipt_path, binding)
        return binding, seed, adapter_dir, training_receipt_path
    model12_dir = Path(model12_dir or model_paths('gemma12b'))
    identity = runtime.gemma12b_identity_binding(model12_dir, report12 or ROOT / 'r0_05_gemma12b_6lf3m9_c/report.json')
    cfg = read(model12_dir / 'generation_config.json')
    eos = runtime._normalized_eos(cfg['eos_token_id'])
    binding = runtime.make_job_binding(condition_id=condition, split=split,
        eos_token_ids=eos, inputs=inputs, evidence=evidence,
        model_identity_sha256=identity, base_model_identity_sha256=identity,
        model_generation_capacity_sha256=cap['sha256'])
    return binding, None, None, None


def run_generation_job(binding_path, run_dir, condition, split, migration_dir,
                       token_check_root, audit_module_path, n1_inputs=None,
                       training_run=None, evaluator_path=EVALUATOR_DEFAULT,
                       model12_dir=None, report12=None, trainer_path=TRAINER_DEFAULT,
                       analyzer_path=ANALYZER_DEFAULT):
    path, release, bound = verify_release(binding_path, trainer_path)
    verified_caps = verify_capacity_set(release,
        import_file('_r1_controller_inference_caps', evaluator_path), evaluator_path)
    need((condition, split) in JOBS, 'Condition/split is not one of the 13 frozen jobs')
    family = 'gemma31b' if condition.startswith('gemma31b_') else 'gemma12b'
    need(verified_caps[family]['path'] == Path(release['generation_capacity_receipts'][family]['path']).resolve(),
         'Selected model capacity receipt differs')
    runtime, engine, policy, evidence_module, ctx, report = load_gpu_context(evaluator_path)
    analysis = read(bound['analysis_binding'])
    audit = import_file('_r1_controller_token_audit', audit_module_path)
    source_rows, source_path = load_eval_sources(migration_dir, split, n1_inputs, analyzer_path)
    token_path = resolve_token_path(token_check_root, 'gemma31b' if family == 'gemma31b' else 'gemma12b', split)
    analyzer = import_file('_r1_controller_analyzer_reference_check', analyzer_path)
    token_rows = analyzer.read_jsonl(token_path)
    source_guard_path = Path(analysis['source_guard_path']).resolve(strict=True)
    need(sha(source_guard_path) == analysis['source_guard_file_sha256'],
         'Source guard bytes differ from the frozen analysis binding')
    source_guard = read(source_guard_path)
    need(source_guard.get(str(source_path)) == sha(source_path),
         'Prompt source rows are not the exact source-guarded input file')
    need(source_guard.get(str(token_path.resolve())) == sha(token_path),
         'R0.10 token-check bytes are not the exact source-guarded file')
    audit_path = Path(audit_module_path).resolve(strict=True)
    need(source_guard.get(str(audit_path)) == sha(audit_path),
         'Prompt-rendering helper is not the source-guarded R0.10 implementation')
    # Align source prompts to the exact frozen reference trace/protocol/pair ordering.
    strict = analyzer.import_strict(ROOT / 'A5_E0_2b_score_audit.py')
    analyzer._strict = strict
    ref_paths = analyzer.find_data_paths(Path(migration_dir))
    refs, ref_hashes = analyzer.load_references(ref_paths)
    need(ref_hashes[split]['sha256'] == analysis['reference_files_sha256'][split],
         'Reference bytes differ from analysis binding')
    need([r['trace_id'] for r in refs[split]] == analysis['expected_trace_ids'][split],
         'Reference order differs from analysis binding')
    need(len(source_rows) == len(refs[split]) and all(
        src.get('trace_id') == ref['trace_id'] and src.get('protocol_id') == ref['protocol_id']
        and (src.get('pair_id') or src.get('trace_id', '').rsplit('_', 1)[0]) == ref['pair_id']
        for src, ref in zip(source_rows, refs[split])),
        'Prompt source rows are not aligned to the frozen analysis references')
    import torch
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_paths(family) if family == 'gemma31b' else (model12_dir or model_paths('gemma12b'))),
        local_files_only=True, trust_remote_code=False)
    inputs = runtime.prepare_model_split_inputs(source_rows, token_rows,
        'gemma31b' if family == 'gemma31b' else 'gemma12b', split, tokenizer, audit)
    del tokenizer
    capacity = verified_caps[family]
    training_receipt = Path(training_run) / 'training_complete.json' if training_run else None
    binding, seed, adapter_dir, training_receipt = make_job_binding(runtime, release, analysis,
        read(F_RUN / 'runtime_binding.json'), capacity, condition, split, inputs,
        training_run, engine, model12_dir, report12)
    folder = Path(run_dir) / 'raw' / condition / split
    lock_path = ROOT / '.r0_05_gpu.lock'
    need(not any(p.is_symlink() for p in (lock_path, *lock_path.parents)), 'GPU lock path linked')
    import fcntl
    with lock_path.open('a', encoding='utf-8') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('GPU is in use by another training/evaluation job') from e
        if family == 'gemma31b':
            capacity_map = dict(ctx.get('generation_capacity_receipts', {})); capacity_map['gemma31b'] = capacity['path']
            ctx['generation_capacity_receipts'] = capacity_map
            runtime.run_31b_condition(engine, policy, ctx, report, condition, split,
                adapter_dir, seed, training_receipt, inputs, binding, folder)
        else:
            cap_path = capacity['path']
            runtime.run_12b_job(policy, model12_dir or model_paths('gemma12b'),
                report12 or ROOT / 'r0_05_gemma12b_6lf3m9_c/report.json',
                ROOT / 'A5_R0_05_gemma12b_preflight.py', cap_path, inputs, binding, folder)
    print('R1_GENERATION_JOB_COMPLETE_OR_RESUMED', condition, split, str(folder))


def run_training(seed, binding_path, output_dir, trainer_path=TRAINER_DEFAULT,
                 resume_from=None):
    need(seed in (101, 102, 103), 'Seed is outside frozen R0.11 schedule')
    verify_release(binding_path, trainer_path)
    cmd = [sys.executable, '-B', '-u', str(Path(trainer_path).resolve()),
           '--train-seed', str(seed), '--output-dir', str(Path(output_dir).resolve()),
           '--formal-run-binding', str(Path(binding_path).resolve())]
    if resume_from:
        cmd += ['--resume-from', str(Path(resume_from).resolve(strict=True))]
    # The called trainer is the only training implementation. This branch is only
    # reachable via the explicit controller --train-seed flag.
    return subprocess.run(cmd, check=True).returncode


def run_analysis(binding_path, run_dir, migration_dir, output_dir,
                 analyzer_path=ANALYZER_DEFAULT, scorer_dir=ROOT):
    _, release, paths = verify_release(binding_path)
    evaluator = Path(release['evaluator_path']).resolve(strict=True)
    runtime = import_file('_r1_controller_inference', evaluator)
    manifest_path = Path(run_dir) / 'outputs_manifest.json'
    runtime.build_formal_output_manifest(Path(run_dir), release['analysis_binding_sha256'],
        release['evaluation_binding_sha256'], manifest_path)
    cmd = [sys.executable, '-B', '-u', str(Path(analyzer_path).resolve()), '--analyze',
        '--binding', str(paths['analysis_binding']), '--outputs-manifest', str(manifest_path),
        '--migration-dir', str(Path(migration_dir).resolve(strict=True)),
        '--output-dir', str(Path(output_dir).resolve()), '--scorer-dir', str(Path(scorer_dir).resolve()),
        '--evaluation-script', str(evaluator)]
    return subprocess.run(cmd, check=True).returncode


def self_test():
    need(len(JOBS) == 13 and sum(COUNTS[s] for _, s in JOBS) == 10080,
         'Frozen job arithmetic')
    need(JOBS[-1] == ('gemma12b_unadapted', 'n1_structural'), '12B only-N1 job')
    need(sum(1 for c, _ in JOBS if c == 'gemma31b_unadapted') == 3, '31B base split count')
    need(not any(s == 'test_length_ood' for _, s in JOBS), 'Length must not be generated separately')
    # Explicit authorization gate must be a strict boolean; strings/absence do not grant access.
    for value in (None, False, 1, 'true'):
        try:
            require_operator_authorization(value, 'constructed formal action')
        except RuntimeError:
            continue
        raise AssertionError('missing/non-boolean operator authorization accepted')
    require_operator_authorization(True, 'constructed formal action')
    with tempfile.TemporaryDirectory(prefix='r1-controller-selftest-') as td:
        root = Path(td)
        need(verify_zero_output_state(root) == {'existing_jobs': 0, 'existing_rows': 0,
             'raw_rows_present': 0, 'partial_shards': 0},
             'Empty output root check')
        job = root / 'raw' / 'gemma31b_unadapted' / 'test_id'
        job.mkdir(parents=True)
        raw_bytes = ('{}\n' * 360).encode('utf-8')
        (job / 'raw_outputs.jsonl').write_bytes(raw_bytes)
        (job / 'job_complete.json').write_text(json.dumps({
            'status': 'R1_RAW_GENERATION_JOB_COMPLETE', 'row_count': 360,
            'raw_outputs_sha256': hashlib.sha256(raw_bytes).hexdigest(),
            'condition_id': 'gemma31b_unadapted', 'split': 'test_id', 'formal_outputs': 360}), encoding='utf-8')
        need(verify_zero_output_state(root) == {'existing_jobs': 1, 'existing_rows': 360,
             'raw_rows_present': 360, 'partial_shards': 0},
             'Bounded partial formal output check')
        (job / 'job_complete.json').write_text(json.dumps({
            'status': 'BROKEN', 'row_count': 360}), encoding='utf-8')
        rejected = False
        try:
            verify_zero_output_state(root)
        except RuntimeError:
            rejected = True
        need(rejected, 'Malformed job receipt must stop preflight')
    need('torch' not in sys.modules, 'CPU controller self-tests must not import Torch')
    print('R1 controller constructed CPU self-tests: PASS')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--binding')
    p.add_argument('--run-dir')
    p.add_argument('--trainer', default=str(TRAINER_DEFAULT))
    p.add_argument('--analyzer', default=str(ANALYZER_DEFAULT))
    p.add_argument('--evaluator', default=str(EVALUATOR_DEFAULT))
    p.add_argument('--train-seed', type=int, choices=(101, 102, 103))
    p.add_argument('--output-dir')
    p.add_argument('--resume-from')
    p.add_argument('--analyze', action='store_true')
    p.add_argument('--run-job', action='store_true')
    p.add_argument('--condition', choices=tuple(sorted({c for c, _ in JOBS})))
    p.add_argument('--split', choices=tuple(COUNTS))
    p.add_argument('--migration-dir')
    p.add_argument('--token-check-root')
    p.add_argument('--audit-module')
    p.add_argument('--n1-inputs')
    p.add_argument('--training-run')
    p.add_argument('--model12-dir')
    p.add_argument('--r005-report')
    p.add_argument('--run-capacity-probe', choices=('gemma31b', 'gemma12b'))
    p.add_argument('--engineering-capacity-only', action='store_true',
                   help='Explicit opt-in for the 512+512 engineering GPU probe; no paper scoring.')
    p.add_argument('--scorer-dir', default=str(ROOT))
    p.add_argument('--authorize-formal-run', action='store_true',
                   help='Explicit operator acknowledgment required for training/generation commands.')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.run_capacity_probe:
        need(args.engineering_capacity_only,
             'Capacity GPU work requires explicit --engineering-capacity-only')
        need(args.output_dir, '--run-capacity-probe requires a fresh --output-dir')
        result = run_capacity_probe(args.run_capacity_probe, args.output_dir, args.evaluator,
            Path(args.model12_dir) if args.model12_dir else model_paths('gemma12b'),
            Path(args.r005_report) if args.r005_report else ROOT / 'r0_05_gemma12b_6lf3m9_c/report.json')
        print('R1_ENGINEERING_CAPACITY_PROBE_COMPLETE', str(result)); return
    need(args.binding, '--binding is required')
    if args.preflight_only:
        need(not args.train_seed and not args.analyze and not args.authorize_formal_run,
             '--preflight-only is CPU-only; omit execution/authorization flags')
        need(args.run_dir, '--preflight-only requires --run-dir')
        result = cpu_preflight(args.binding, args.run_dir, args.trainer, args.evaluator, args.analyzer)
        print(json.dumps(result, indent=2)); return
    if args.train_seed is not None:
        require_operator_authorization(args.authorize_formal_run, 'Training')
        need(args.output_dir, '--train-seed requires --output-dir')
        run_training(args.train_seed, args.binding, args.output_dir, args.trainer, args.resume_from)
        return
    if args.run_job:
        require_operator_authorization(args.authorize_formal_run, 'Formal generation')
        for key in ('condition', 'split', 'run_dir', 'migration_dir',
                    'token_check_root', 'audit_module'):
            need(getattr(args, key), '--run-job requires --' + key.replace('_', '-'))
        run_generation_job(args.binding, args.run_dir, args.condition, args.split,
            args.migration_dir, args.token_check_root, args.audit_module, args.n1_inputs,
            args.training_run, args.evaluator,
            Path(args.model12_dir) if args.model12_dir else None,
            Path(args.r005_report) if args.r005_report else None, args.trainer, args.analyzer)
        return
    if args.analyze:
        need(args.run_dir and args.migration_dir and args.output_dir,
             '--analyze requires --run-dir, --migration-dir, --output-dir')
        run_analysis(args.binding, args.run_dir, args.migration_dir, args.output_dir,
                     args.analyzer, args.scorer_dir)
        return
    p.error('Choose --self-test, --preflight-only, --run-capacity-probe, --train-seed, --run-job, or --analyze.')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print('R1_CONTROLLER_STOPPED:', type(e).__name__, str(e), file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
