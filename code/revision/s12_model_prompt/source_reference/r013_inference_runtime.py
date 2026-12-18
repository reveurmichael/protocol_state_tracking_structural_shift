"""R1 inference primitives; draft bound runtime, no CLI or model load on import.

The parent R1 controller must bind the frozen plan, R0.12F completion, source/data
hashes, scorers, and this module before any formal output. This module deliberately
does not load gold labels. The 12B loader is an inference-only adaptation of the
hash-pinned R0.05 loader; source and weight identities are checked before and after
its single N1 job.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PLAN_HASH = '8684b91c4a5c2f354e8d3eae7c2d2905911858334dedc65362023f694fc98664'
F_STATUS = 'R0_12F_REAL_DATA_PREFLIGHT_PASS_FORMAL_RUNNER_PENDING'
FORMAT = 'R1_INFERENCE_JOB_BINDING_V1'
RAW_SCHEMA_VERSION = 'R1_RAW_OUTPUT_ROW_V1'
CONDITIONS = (
    'gemma31b_unadapted', 'gemma31b_sft_seed101',
    'gemma31b_sft_seed102', 'gemma31b_sft_seed103', 'gemma12b_unadapted',
)
SPLIT_COUNTS = {'test_id': 360, 'test_family_ood': 1200, 'n1_structural': 768}
LENGTH_SLICE_COUNT = 220  # A Family subset, generated once and derived by trace_id.
EOS_31B = (1, 106, 50)
GEMMA12B_REPO = 'google/gemma-4-12B-it'
GEMMA12B_REVISION = '43c9d014b231474fa7212dbb48a762566c2b255d'
GEMMA31B_REPO = 'google/gemma-4-31B-it'
GEMMA31B_REVISION = '842da3794eaa0b77d5f08bae87a17459d91ff475'
GEMMA12B_SOURCE_SHA256 = 'd144a721de729eec8e260e88cb0b05c7091d0b929135d14cdfb81e4f73536031'
GEMMA12B_SOURCE_LINUX = Path('./experiment_workspace/A5_R0_05_gemma12b_preflight.py')
GEMMA12B_MODEL_LINUX = Path('./experiment_workspace/models/gemma-4-12B-it-43c9d014')
REVISION_ENV_LINUX = Path('./experiment_workspace/revision_env_v1')
GEMMA12B_VERSIONS = {
    'torch': '2.8.0+cu128', 'transformers': '5.25.0', 'peft': '0.22.0',
    'accelerate': '1.16.0', 'bitsandbytes': '0.50.2',
}
GEMMA12B_FILES = {
    '.gitattributes': (1624, 'git', '1763cfcfbcad0bb3448a815389cf87a1246ab0b4'),
    'README.md': (28484, 'git', '99f6f1ce7651f7c7436612f82038ddc7258542c1'),
    'chat_template.jinja': (18683, 'git', '4741bf6e4132ba23a5537f9d6e74e9a6d613d7cd'),
    'config.json': (4423, 'git', '324c841b79e36f42e27f08c572c327533469c859'),
    'generation_config.json': (260, 'git', 'd09dccf1b9aee197ef72a6e88a1ceff74b842ff3'),
    'processor_config.json': (1382, 'git', 'b889adcd78015bf5a0139438c5fb0b7067529a61'),
    'tokenizer_config.json': (3089, 'git', '6520cdc25462a5eba96fdac6d8cf3caa461feb35'),
    'tokenizer.json': (32157161, 'sha256', '9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb'),
    'model.safetensors': (23919549408, 'sha256', '5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d'),
}
DECODER = {
    'do_sample': False, 'num_beams': 1, 'max_new_tokens': 512,
    'enable_thinking': False, 'batch_size': 1, 'use_cache': True,
    'pad_token_id': 0, 'input_cap': 512, 'prompt_plus_output_envelope': 1024,
    'sampling_only_generation_fields': 'ALL_NONE',
}
RAW_FIELDS = (
    'schema_version', 'condition_id', 'split', 'trace_id', 'protocol_id', 'pair_id',
    'raw_prediction', 'generated_token_ids', 'token_limit_hit', 'latency_seconds',
    'eos_token_id', 'status', 'error_type', 'error_message',
)
RAW_SCHEMA_CONTRACT = {
    'schema_version': RAW_SCHEMA_VERSION, 'fields': RAW_FIELDS,
    'types': {'raw_prediction': 'str|null', 'generated_token_ids': 'list[int]',
              'token_limit_hit': 'bool', 'latency_seconds': 'finite number|null',
              'eos_token_id': 'int|null', 'status': ['generated', 'generation_error'],
              'error_type': 'str|null', 'error_message': 'str|null'},
    'gold_in_row': False, 'retry': False,
}
RAW_SCHEMA_SHA256 = hashlib.sha256(json.dumps(
    RAW_SCHEMA_CONTRACT, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def object_sha(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_12b_source(path=GEMMA12B_SOURCE_LINUX):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), 'Pinned R0.05 12B loader source is missing/unsafe')
    actual = sha(path)
    need(actual == GEMMA12B_SOURCE_SHA256, 'Pinned R0.05 12B loader source hash changed')
    return actual


def verify_12b_model_identity(model_dir=GEMMA12B_MODEL_LINUX, with_files=False):
    """Rehash the exact R0.05 model payload and verify its completed-download receipt."""
    model_dir = Path(model_dir)
    need(model_dir.is_dir() and not model_dir.is_symlink(), 'Pinned 12B model directory missing/unsafe')
    receipt_path = model_dir / 'download_complete.json'
    need(receipt_path.is_file() and not receipt_path.is_symlink(), '12B download receipt missing/unsafe')
    receipt = read_json(receipt_path)
    need(receipt.get('status') == 'R0_04_MODEL_DOWNLOAD_VERIFIED'
         and receipt.get('repository') == GEMMA12B_REPO
         and receipt.get('revision') == GEMMA12B_REVISION
         and receipt.get('full_weight_hash_verified') is True
         and receipt.get('verified_files') == len(GEMMA12B_FILES), '12B download receipt identity/status mismatch')
    listed = receipt.get('files')
    need(isinstance(listed, list) and len(listed) == len(GEMMA12B_FILES), '12B receipt file inventory malformed')
    by_name = {entry.get('name'): entry for entry in listed if isinstance(entry, dict)}
    need(set(by_name) == set(GEMMA12B_FILES), '12B receipt file names differ from pinned R0.05 manifest')
    identity = {}
    for name, (expected_size, algorithm, expected_upstream) in GEMMA12B_FILES.items():
        path = model_dir / name
        need(path.is_file() and not path.is_symlink(), '12B model file missing/unsafe: ' + name)
        need(path.stat().st_size == expected_size, '12B model file size changed: ' + name)
        entry = by_name[name]
        need(entry.get('bytes') == expected_size and entry.get('upstream_integrity_verified') is True,
             '12B receipt entry not fully verified: ' + name)
        h256 = hashlib.sha256()
        h1 = hashlib.sha1(f'blob {expected_size}\0'.encode()) if algorithm == 'git' else None
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h256.update(block)
                if h1 is not None:
                    h1.update(block)
        actual_upstream = h1.hexdigest() if h1 is not None else h256.hexdigest()
        actual_sha256 = h256.hexdigest()
        need(actual_upstream == expected_upstream, '12B pinned upstream content hash mismatch: ' + name)
        need(entry.get('sha256') == actual_sha256, '12B receipt content hash mismatch: ' + name)
        identity[name] = {'bytes': expected_size, 'sha256': actual_sha256}
    identity['download_complete.json'] = {'bytes': receipt_path.stat().st_size, 'sha256': sha(receipt_path)}
    digest = object_sha({'repo': GEMMA12B_REPO, 'revision': GEMMA12B_REVISION, 'files': identity})
    return (digest, identity) if with_files else digest


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def reject(value):
        raise RuntimeError('Non-finite JSON number: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      object_pairs_hook=unique, parse_constant=reject)


def parse_json_line(text):
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def reject(value):
        raise RuntimeError('Non-finite JSON number: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def write_new(path, value):
    path = Path(path)
    need(not path.is_symlink(), 'Refusing linked output file: ' + str(path))
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(stable(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate_input_rows(rows, split):
    """Accept prompt-only rows; reference/gold fields are forbidden at this boundary."""
    need(split in SPLIT_COUNTS, 'Unknown formal split')
    need(isinstance(rows, list) and len(rows) == SPLIT_COUNTS[split],
         'Input split is incomplete: ' + split)
    ids = []
    for row in rows:
        need(isinstance(row, dict), 'Prepared inference input must be a mapping')
        need(set(row) == {'trace_id', 'protocol_id', 'pair_id', 'prompt_ids', 'prompt_token_sha256'},
             'Prepared input schema differs or includes a forbidden extra field (gold must be joined only by analyzer)')
        need(all(isinstance(row[k], str) and row[k] for k in ('trace_id', 'protocol_id', 'pair_id')),
             'Missing input identity')
        ids.append(row['trace_id'])
        prompt = row['prompt_ids']
        need(isinstance(prompt, list) and 0 < len(prompt) <= DECODER['input_cap'],
             'Prompt length exceeds fixed input cap; no truncation')
        need(all(type(token) is int and token >= 0 for token in prompt), 'Invalid prompt token IDs')
        need(prompt[0] == 2, 'Prompt BOS differs from bound tokenizer')
        need(len(prompt) + DECODER['max_new_tokens'] <= DECODER['prompt_plus_output_envelope'],
             'Prompt plus generation budget exceeds frozen envelope')
        need(row['prompt_token_sha256'] == object_sha(prompt), 'Prompt token hash mismatch')
    need(len(ids) == len(set(ids)), 'Duplicate input trace IDs')
    return ids


def input_order_sha(rows):
    return object_sha([{k: row[k] for k in ('trace_id', 'protocol_id', 'pair_id',
                                              'prompt_token_sha256')} for row in rows])


def validate_job_binding(binding, rows, condition_id, split):
    need(isinstance(binding, dict), 'Job binding must be a mapping')
    required = {
        'format', 'plan_hash', 'f_preflight_status', 'f_preflight_receipt_sha256',
        'f_preflight_binding_sha256', 'numerical_policy_amendment_sha256',
        'implementation_sha256', 'analyzer_contract_sha256', 'source_guard_sha256',
        'analysis_binding_sha256', 'evaluation_binding_sha256',
        'condition_id', 'split', 'model_repository', 'model_revision', 'model_identity_sha256',
        'adapter_model_sha256', 'adapter_config_sha256', 'training_receipt_sha256',
        'checkpoint_receipt_sha256',
        'base_model_identity_sha256', 'model_generation_capacity_sha256', 'eos_token_ids',
        'decoder', 'expected_input_count', 'ordered_input_sha256',
        'scope', 'formal_outputs_permitted',
    }
    need(set(binding) == required, 'Job binding keys differ from frozen R1 contract')
    need(binding['format'] == FORMAT and binding['plan_hash'] == PLAN_HASH, 'Plan/format binding mismatch')
    need(binding['f_preflight_status'] == F_STATUS, 'R0.12F completion status is not PASS')
    need(binding['condition_id'] == condition_id and condition_id in CONDITIONS, 'Condition identity mismatch')
    need(binding['split'] == split and split in SPLIT_COUNTS, 'Split identity mismatch')
    need(binding['expected_input_count'] == SPLIT_COUNTS[split], 'Wrong fixed denominator')
    if condition_id.startswith('gemma31b_'):
        need(binding['model_repository'] == GEMMA31B_REPO
             and binding['model_revision'] == GEMMA31B_REVISION,
             '31B repository/revision differs from the pinned plan')
    else:
        need(binding['model_repository'] == GEMMA12B_REPO
             and binding['model_revision'] == GEMMA12B_REVISION,
             '12B repository/revision differs from the pinned R0.05 model')
    need(binding['ordered_input_sha256'] == input_order_sha(rows), 'Input order/token identity mismatch')
    need(binding['analyzer_contract_sha256'] == RAW_SCHEMA_SHA256, 'Raw schema/analyzer contract mismatch')
    need(binding['decoder'] == DECODER, 'Decoder differs from frozen non-sampling policy')
    need(isinstance(binding['eos_token_ids'], list) and binding['eos_token_ids']
         and all(type(x) is int for x in binding['eos_token_ids'])
         and len(set(binding['eos_token_ids'])) == len(binding['eos_token_ids']), 'Invalid EOS list')
    if condition_id.startswith('gemma31b_'):
        need(binding['eos_token_ids'] == list(EOS_31B), '31B EOS list differs from bound plan')
    else:
        need(condition_id == 'gemma12b_unadapted' and split == 'n1_structural',
             '12B is planned only for the fixed N1 structural slice')
    need(binding['scope'] == 'FORMAL_NATIVE_GENERATION' and binding['formal_outputs_permitted'] is True,
         'Formal output permit not bound by parent controller')
    for key in ('f_preflight_receipt_sha256', 'f_preflight_binding_sha256',
                'numerical_policy_amendment_sha256', 'source_guard_sha256', 'model_identity_sha256',
                'base_model_identity_sha256', 'model_generation_capacity_sha256',
                'analysis_binding_sha256', 'evaluation_binding_sha256'):
        need(isinstance(binding[key], str) and len(binding[key]) == 64
             and all(c in '0123456789abcdef' for c in binding[key]), 'Invalid hash in binding: ' + key)
    adapter_keys = ('adapter_model_sha256', 'adapter_config_sha256',
                    'training_receipt_sha256', 'checkpoint_receipt_sha256')
    if condition_id == 'gemma31b_unadapted' or condition_id == 'gemma12b_unadapted':
        need(all(binding[key] is None for key in adapter_keys),
             'Unadapted baseline cannot be bound to a training adapter/receipt')
    else:
        need(all(isinstance(binding[key], str) and len(binding[key]) == 64
                 and all(c in '0123456789abcdef' for c in binding[key]) for key in adapter_keys),
             'SFT output must bind adapter bytes and both completion receipts')
    need(isinstance(binding['implementation_sha256'], dict) and binding['implementation_sha256'],
         'Implementation hashes absent')
    for name, value in binding['implementation_sha256'].items():
        need(isinstance(name, str) and isinstance(value, str) and len(value) == 64
             and all(c in '0123456789abcdef' for c in value),
             'Invalid implementation hash')


def make_job_binding(*, condition_id, split, eos_token_ids, inputs, evidence,
                     model_identity_sha256, base_model_identity_sha256,
                     model_generation_capacity_sha256, adapter_model_sha256=None,
                     adapter_config_sha256=None, training_receipt_sha256=None,
                     checkpoint_receipt_sha256=None):
    """Pure constructor for a controller-verified, analysis-bound per-job record.

    `evidence` must be the exact approved binding values produced by the parent
    controller. This function does not discover/approve evidence or grant permission.
    """
    evidence_fields = {
        'f_preflight_receipt_sha256', 'f_preflight_binding_sha256',
        'numerical_policy_amendment_sha256', 'implementation_sha256',
        'analyzer_contract_sha256', 'source_guard_sha256',
        'analysis_binding_sha256', 'evaluation_binding_sha256',
    }
    need(isinstance(evidence, dict) and set(evidence) == evidence_fields,
         'Controller evidence object differs from the frozen per-job contract')
    binding = {
        'format': FORMAT, 'plan_hash': PLAN_HASH, 'f_preflight_status': F_STATUS,
        **evidence, 'condition_id': condition_id, 'split': split,
        'model_repository': GEMMA31B_REPO if condition_id.startswith('gemma31b_') else GEMMA12B_REPO,
        'model_revision': GEMMA31B_REVISION if condition_id.startswith('gemma31b_') else GEMMA12B_REVISION,
        'model_identity_sha256': model_identity_sha256,
        'adapter_model_sha256': adapter_model_sha256,
        'adapter_config_sha256': adapter_config_sha256,
        'training_receipt_sha256': training_receipt_sha256,
        'checkpoint_receipt_sha256': checkpoint_receipt_sha256,
        'base_model_identity_sha256': base_model_identity_sha256,
        'model_generation_capacity_sha256': model_generation_capacity_sha256,
        'eos_token_ids': list(eos_token_ids), 'decoder': DECODER,
        'expected_input_count': SPLIT_COUNTS[split],
        'ordered_input_sha256': input_order_sha(inputs),
        'scope': 'FORMAL_NATIVE_GENERATION', 'formal_outputs_permitted': True,
    }
    validate_job_binding(binding, inputs, condition_id, split)
    return binding


def canonical_record(condition_id, split, input_row, token_ids, raw_prediction,
                     latency_seconds, eos_ids):
    need(condition_id in CONDITIONS and split in SPLIT_COUNTS, 'Unknown condition/split')
    need(isinstance(token_ids, list) and all(type(x) is int and x >= 0 for x in token_ids),
         'Generated token IDs are invalid')
    need(isinstance(raw_prediction, str), 'Generated prediction must preserve the complete decoded text')
    need(type(latency_seconds) in (int, float) and math.isfinite(latency_seconds) and latency_seconds >= 0,
         'Generation latency must be finite and nonnegative')
    eos = token_ids[-1] if token_ids and token_ids[-1] in eos_ids else None
    limit_hit = len(token_ids) == DECODER['max_new_tokens'] and eos is None
    record = {
        'schema_version': RAW_SCHEMA_VERSION,
        'condition_id': condition_id,
        'split': split,
        'trace_id': input_row['trace_id'],
        'protocol_id': input_row['protocol_id'],
        'pair_id': input_row['pair_id'],
        'raw_prediction': raw_prediction,
        'generated_token_ids': token_ids,
        'token_limit_hit': limit_hit,
        'latency_seconds': float(latency_seconds),
        'eos_token_id': eos,
        'status': 'generated',
        'error_type': None,
        'error_message': None,
    }
    validate_raw_record(record, condition_id, split)
    return record


def generation_error_record(condition_id, split, input_row, error):
    """Retain one technical failure and leave the job incomplete; never retry implicitly."""
    return {
        'schema_version': RAW_SCHEMA_VERSION, 'condition_id': condition_id, 'split': split,
        'trace_id': input_row['trace_id'], 'protocol_id': input_row['protocol_id'],
        'pair_id': input_row['pair_id'], 'raw_prediction': None, 'generated_token_ids': [],
        'token_limit_hit': False, 'latency_seconds': None, 'eos_token_id': None,
        'status': 'generation_error', 'error_type': type(error).__name__,
        'error_message': str(error),
    }


def validate_raw_record(record, condition_id, split):
    need(isinstance(record, dict) and set(record) == set(RAW_FIELDS), 'Raw prediction schema differs')
    need(record['schema_version'] == RAW_SCHEMA_VERSION and record['condition_id'] == condition_id
         and record['split'] == split, 'Raw prediction identity differs')
    need(all(isinstance(record[k], str) and record[k] for k in ('trace_id', 'protocol_id', 'pair_id')),
         'Raw output identity missing')
    need(type(record['token_limit_hit']) is bool, 'token_limit_hit must be boolean')
    need(isinstance(record['generated_token_ids'], list)
         and all(type(x) is int and x >= 0 for x in record['generated_token_ids']), 'Bad generated IDs')
    if record['status'] == 'generated':
        need(record['raw_prediction'] is not None and isinstance(record['raw_prediction'], str),
             'A generated row must preserve its full raw text')
        need(record['error_type'] is None and record['error_message'] is None, 'Generated row contains an error')
        need(type(record['latency_seconds']) in (int, float)
             and math.isfinite(record['latency_seconds']) and record['latency_seconds'] >= 0,
             'Generated row latency invalid')
        if record['eos_token_id'] is not None:
            need(type(record['eos_token_id']) is int and record['generated_token_ids']
                 and record['generated_token_ids'][-1] == record['eos_token_id'], 'EOS ID inconsistent')
        need(record['token_limit_hit'] == (
            len(record['generated_token_ids']) == DECODER['max_new_tokens']
            and record['eos_token_id'] is None), 'Token-limit flag differs from the preserved token IDs')
        need(record['eos_token_id'] is None or type(record['eos_token_id']) is int,
             'EOS ID must be an integer or null')
    else:
        need(record['status'] == 'generation_error', 'Unknown generation status')
        need(record['raw_prediction'] is None and record['generated_token_ids'] == []
             and record['latency_seconds'] is None and record['eos_token_id'] is None
             and record['token_limit_hit'] is False, 'Failed row must not invent output')
        need(isinstance(record['error_type'], str) and isinstance(record['error_message'], str),
             'Failed row lacks its technical error')
        need(bool(record['error_type']) and bool(record['error_message']), 'Failure explanation is empty')


def make_greedy_generation_config(config_class, eos_ids):
    """Create exact frozen greedy settings and clear sampling-only GenerationConfig defaults."""
    need(isinstance(eos_ids, (list, tuple)) and eos_ids and all(type(x) is int for x in eos_ids),
         'Invalid bound EOS list')
    config = config_class(
        do_sample=False, num_beams=1, max_new_tokens=512, min_new_tokens=0,
        use_cache=True, bos_token_id=2, eos_token_id=list(eos_ids), pad_token_id=0,
        return_dict_in_generate=False, output_scores=False,
    )
    for name in ('temperature', 'top_k', 'top_p', 'typical_p', 'min_p',
                 'epsilon_cutoff', 'eta_cutoff'):
        if hasattr(config, name):
            setattr(config, name, None)
    need(config.do_sample is False and config.num_beams == 1 and config.max_new_tokens == 512
         and config.use_cache is True and config.pad_token_id == 0
         and list(config.eos_token_id) == list(eos_ids), 'GenerationConfig differs from frozen decoder')
    need(all(getattr(config, name, None) is None for name in
             ('temperature', 'top_k', 'top_p', 'typical_p', 'min_p', 'epsilon_cutoff', 'eta_cutoff')),
         'Sampling-only flags were not cleared')
    return config


def greedy_generate_one(runtime, tokenizer, input_row, eos_ids, condition_id, split):
    """Generate one complete raw answer. Requires caller's strict/math context."""
    runtime._require_execution_policy()
    need(runtime.model is not None, 'No model loaded for generation')
    torch = runtime._torch
    need(len(input_row['prompt_ids']) <= 512 and len(input_row['prompt_ids']) + 512 <= 1024,
         'Generation budget exceeds frozen envelope; no truncation')
    from transformers import GenerationConfig
    config = make_greedy_generation_config(GenerationConfig, eos_ids)
    runtime.model.eval()
    ids = torch.tensor([input_row['prompt_ids']], dtype=torch.long, device='cuda:0')
    attention = torch.ones_like(ids)
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = runtime.model.generate(input_ids=ids, attention_mask=attention,
                                        generation_config=config)
    torch.cuda.synchronize()
    latency = time.monotonic() - started
    need(output.ndim == 2 and output.shape[0] == 1
         and output.shape[1] >= len(input_row['prompt_ids']), 'Unexpected generate return shape')
    need(output[0, :len(input_row['prompt_ids'])].tolist() == input_row['prompt_ids'],
         'Generation output did not retain the exact prompt prefix')
    token_ids = output[0, len(input_row['prompt_ids']):].tolist()
    need(len(token_ids) <= 512, 'Invalid generated continuation length')
    raw = tokenizer.decode(token_ids, skip_special_tokens=False,
                           clean_up_tokenization_spaces=False)
    result = canonical_record(condition_id, split, input_row,
                              token_ids, raw, latency, eos_ids)
    del output, ids, attention
    return result


def prepare_row_from_prompt(trace_id, protocol_id, pair_id, prompt_ids):
    """Pure helper for a caller that already verified the R0.10 prompt-token record."""
    row = {'trace_id': trace_id, 'protocol_id': protocol_id, 'pair_id': pair_id,
           'prompt_ids': list(prompt_ids), 'prompt_token_sha256': object_sha(list(prompt_ids))}
    need(isinstance(prompt_ids, list) and prompt_ids and all(type(x) is int for x in prompt_ids),
         'Invalid prompt IDs')
    need(row['prompt_token_sha256'] == object_sha(row['prompt_ids']), 'Prompt token hash helper failed')
    return row


def prepare_model_split_inputs(source_rows, token_check_rows, model_name, split,
                               tokenizer, audit_module):
    """Rerender prompts and match each one to its model/split R0.10 token receipt.

    `source_rows` must come from the R0.10 reference helper's verified normalized
    dataset (the row may contain gold locally, but only system/user messages enter this
    function's output). `token_check_rows` must be the ordered, hash-bound R0.10 JSONL.
    The returned rows contain no gold fields.
    """
    need(model_name in ('gemma12b', 'gemma31b') and split in SPLIT_COUNTS,
         'Unknown model/split source for prompt preparation')
    expected = SPLIT_COUNTS[split]
    need(isinstance(source_rows, list) and len(source_rows) == expected,
         'Source rows do not meet the fixed denominator')
    need(isinstance(token_check_rows, list) and len(token_check_rows) == expected,
         'R0.10 token-check rows do not meet the fixed denominator')
    prepared = []
    for source, token_check in zip(source_rows, token_check_rows):
        need(source['trace_id'] == token_check.get('trace_id')
             and source['protocol_id'] == token_check.get('protocol_id')
             and token_check.get('split') == split,
             'Source/token-check identity or order differs')
        messages = source.get('messages')
        need(isinstance(messages, list) and len(messages) >= 2,
             'Verified source row lacks its original system/user prompt')
        prompt_messages = [{'role': item.get('role'), 'content': item.get('content')}
                           for item in messages[:2]]
        need([item['role'] for item in prompt_messages] == ['system', 'user']
             and all(isinstance(item['content'], str) and item['content'] for item in prompt_messages),
             'Prompt must contain only the exact system/user messages')
        rendered, prompt_ids = audit_module.render_prompt(tokenizer, prompt_messages, thinking=False)
        need(hashlib.sha256(rendered.encode('utf-8')).hexdigest() == token_check.get('prompt_sha256'),
             'Rendered prompt text hash differs from R0.10 token receipt')
        need(object_sha(prompt_ids) == token_check.get('prompt_token_sha256'),
             'Rendered prompt token hash differs from R0.10 token receipt')
        need(len(prompt_ids) == token_check.get('lengths', {}).get('prompt'),
             'Rendered prompt token count differs from R0.10 token receipt')
        pair_id = source.get('pair_id')
        if pair_id is None:
            match = __import__('re').fullmatch(r'(.+)_(valid|invalid)', source['trace_id'])
            need(match is not None, 'Cannot derive pair ID from verified trace ID')
            pair_id = match.group(1)
        row = prepare_row_from_prompt(source['trace_id'], source['protocol_id'], pair_id, prompt_ids)
        need(row['prompt_token_sha256'] == token_check['prompt_token_sha256'],
             'Prepared prompt hash changed after R0.10 comparison')
        prepared.append(row)
    validate_input_rows(prepared, split)
    return prepared


def run_31b_condition(engine_module, policy_helper, ctx, report, condition_id, split,
                      adapter_dir, seed, training_receipt_path, inputs, binding, folder):
    """Load/generate/release one 31B condition under the outer strict/math context.

    The controller must validate the condition-to-adapter mapping and receipt before
    calling this. For `gemma31b_unadapted`, adapter_dir must be None and seed is 101,
    which creates the matched prepared-base zero-LoRA path used by the R0.11 plan.
    """
    need(condition_id.startswith('gemma31b_'), 'This loader supports 31B conditions only')
    if condition_id == 'gemma31b_unadapted':
        need(adapter_dir is None and seed == 101, 'Unadapted condition must use fresh seed101 zero LoRA')
    else:
        need(condition_id == 'gemma31b_sft_seed' + str(seed)
             and seed in (101, 102, 103) and adapter_dir is not None,
             'SFT condition/adapter mapping differs')
    preflight = preflight_bound_jsonl_job(folder, binding, inputs)
    if preflight['complete']:
        return preflight['receipt']
    if preflight['next_offset'] == SPLIT_COUNTS[split]:
        # All raw rows are already complete and verified; finish their receipt on CPU.
        return run_bound_jsonl_job(folder, binding, inputs,
                                   lambda _row: (_ for _ in ()).throw(AssertionError('unexpected generation')))
    identity_before = verify_31b_condition_identity(engine_module, ctx, condition_id, seed,
                                                     adapter_dir, training_receipt_path, binding)
    capacity_receipts = ctx.get('generation_capacity_receipts')
    need(isinstance(capacity_receipts, dict), 'Controller must bind the 31B capacity receipt')
    capacity_path = capacity_receipts.get('gemma31b', capacity_receipts.get(condition_id))
    need(capacity_path is not None, '31B model-family capacity receipt is missing')
    validate_model_capacity_receipt(capacity_path, binding, 'gemma31b')
    import torch
    runtime = engine_module.Runtime(ctx['plan'], ctx['prior31'], report)
    with policy_helper.strict_math_policy(torch, report):
        try:
            runtime.load(seed=seed, adapter_dir=adapter_dir)
            eos_ids = list(binding['eos_token_ids'])
            need(list(runtime.model.generation_config.eos_token_id) == eos_ids,
                 'Loaded 31B EOS differs from hash-bound evaluation identity')
            need(runtime.tokenizer.bos_token_id == 2 and runtime.tokenizer.pad_token_id == 0,
                 'Loaded 31B tokenizer special IDs differ from audit')
            def generate(row):
                return greedy_generate_one(runtime, runtime.tokenizer, row, eos_ids, condition_id, split)
            return run_bound_jsonl_job(folder, binding, inputs, generate)
        finally:
            if runtime.model is not None:
                runtime.release()
            identity_after = verify_31b_condition_identity(engine_module, ctx, condition_id, seed,
                                                           adapter_dir, training_receipt_path, binding)
            need(identity_after == identity_before,
                 '31B weights/adapter/training receipt changed during formal generation')


def validate_job_folder(folder, binding):
    folder = Path(folder)
    need(not folder.is_symlink() and folder.is_dir(), 'Job output directory must already exist and be unlinked')
    binding_file = folder / 'job_binding.json'
    need(binding_file.is_file() and not binding_file.is_symlink(), 'Missing bound job manifest')
    prior = read_json(binding_file)
    need(stable(prior) == stable(binding), 'Refusing to resume a job under a changed binding')
    return folder


def preflight_bound_jsonl_job(folder, binding, inputs):
    """CPU-only provenance/resume gate; call before creating/loading any model.

    The parent controller owns the plan/evidence bindings. This function creates only
    the job folder and binding receipt if they are absent and the folder is empty. It
    never rewrites an existing output shard or a completed receipt.
    """
    ids = validate_input_rows(inputs, binding['split'])
    validate_job_binding(binding, inputs, binding['condition_id'], binding['split'])
    folder = Path(folder)
    need(not folder.is_symlink(), 'Job output directory must not be a symlink')
    folder.mkdir(parents=True, exist_ok=True)
    binding_path = folder / 'job_binding.json'
    output = folder / 'raw_outputs.jsonl'
    complete = folder / 'job_complete.json'
    need(not output.is_symlink() and not complete.is_symlink(), 'Linked job artifact rejected')
    if binding_path.exists():
        validate_job_folder(folder, binding)
    else:
        need(not output.exists() and not complete.exists()
             and not any(folder.iterdir()), 'Unbound preexisting job artifacts; refusing to adopt or overwrite')
        write_new(binding_path, binding)
    existing = verify_existing_rows(output, binding, inputs)
    if complete.exists():
        receipt = read_json(complete)
        need(receipt.get('status') == 'R1_RAW_GENERATION_JOB_COMPLETE'
             and receipt.get('binding_sha256') == sha(binding_path)
             and receipt.get('raw_outputs_sha256') == sha(output)
             and receipt.get('row_count') == len(inputs)
             and receipt.get('ordered_trace_ids_sha256') == object_sha(ids)
             and existing == len(inputs), 'Existing completion receipt is invalid')
        return {'complete': True, 'next_offset': existing, 'receipt': receipt}
    return {'complete': False, 'next_offset': existing, 'receipt': None}


def verify_existing_rows(path, binding, inputs):
    """Verify a durable prefix before append; never discard or repair a partial/corrupt file."""
    path = Path(path)
    if not path.exists():
        return 0
    need(path.is_file() and not path.is_symlink(), 'Output shard must be a regular file')
    raw_lines = path.read_bytes().splitlines(keepends=True)
    need(all(line.endswith(b'\n') for line in raw_lines),
         'Incomplete final JSONL line; preserve it and start a new version after diagnosis')
    need(len(raw_lines) <= len(inputs), 'Output has more rows than the fixed denominator')
    condition, split = binding['condition_id'], binding['split']
    for offset, raw_line in enumerate(raw_lines):
        row = parse_json_line(raw_line.decode('utf-8'))
        need(raw_line == (stable(row) + '\n').encode('utf-8'),
             'Existing raw output line is not canonical JSON; preserve and diagnose')
        validate_raw_record(row, condition, split)
        expected = inputs[offset]
        need(row['trace_id'] == expected['trace_id'] and row['protocol_id'] == expected['protocol_id']
             and row['pair_id'] == expected['pair_id'], 'Existing rows are not the exact fixed ordered prefix')
        need(row['status'] == 'generated',
             'Existing technical generation error blocks automatic retry; preserve and diagnose')
    return len(raw_lines)


def run_bound_jsonl_job(folder, binding, inputs, generate_one):
    """Append only a verified prefix; complete receipt is exclusive and hash-bound.

    `generate_one(input_row)` must return a canonical generated row. An exception is
    written as one generation_error row and re-raised; that job deliberately remains
    incomplete and is never automatically retried.
    """
    condition, split = binding['condition_id'], binding['split']
    preflight = preflight_bound_jsonl_job(folder, binding, inputs)
    if preflight['complete']:
        return preflight['receipt']
    ids = validate_input_rows(inputs, split)
    folder = Path(folder)
    binding_path = folder / 'job_binding.json'
    output = folder / 'raw_outputs.jsonl'
    complete = folder / 'job_complete.json'
    if complete.exists():
        need(not complete.is_symlink(), 'Linked job receipt rejected')
        receipt = read_json(complete)
        need(receipt['status'] == 'R1_RAW_GENERATION_JOB_COMPLETE'
             and receipt['binding_sha256'] == sha(binding_path)
             and receipt['raw_outputs_sha256'] == sha(output)
             and receipt['row_count'] == len(inputs)
             and receipt['ordered_trace_ids_sha256'] == object_sha(ids),
             'Completed job receipt/output binding differs')
        verify_existing_rows(output, binding, inputs)
        return receipt
    start_at = verify_existing_rows(output, binding, inputs)
    mode = 'ab' if start_at else 'xb'
    with output.open(mode) as stream:
        for offset in range(start_at, len(inputs)):
            try:
                record = generate_one(inputs[offset])
                validate_raw_record(record, condition, split)
                need(record['trace_id'] == inputs[offset]['trace_id'], 'Generator returned wrong trace_id')
            except Exception as error:
                failure = generation_error_record(condition, split, inputs[offset], error)
                stream.write((stable(failure) + '\n').encode('utf-8'))
                stream.flush()
                os.fsync(stream.fileno())
                raise RuntimeError('Generation stopped after retaining one technical error row; no retry') from error
            stream.write((stable(record) + '\n').encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        stream.flush()
        os.fsync(stream.fileno())
    need(verify_existing_rows(output, binding, inputs) == len(inputs), 'Output coverage incomplete')
    receipt = {
        'status': 'R1_RAW_GENERATION_JOB_COMPLETE', 'binding_sha256': sha(binding_path),
        'raw_outputs_sha256': sha(output), 'row_count': len(inputs),
        'ordered_trace_ids_sha256': object_sha(ids), 'condition_id': condition,
        'split': split, 'formal_outputs': len(inputs), 'complete_rows_have_no_gold': True,
        'all_generated_rows_retained_in_fixed_denominator': True,
    }
    write_new(complete, receipt)
    return receipt


def expected_formal_jobs():
    jobs = []
    for condition_id in CONDITIONS[:4]:
        for split in ('test_id', 'test_family_ood', 'n1_structural'):
            jobs.append((condition_id, split, SPLIT_COUNTS[split]))
    jobs.append(('gemma12b_unadapted', 'n1_structural', SPLIT_COUNTS['n1_structural']))
    need(len(jobs) == 13 and sum(item[2] for item in jobs) == 10080,
         'Frozen formal job schedule arithmetic changed')
    return jobs


def build_formal_output_manifest(run_dir, analysis_binding_sha256,
                                 evaluation_binding_sha256, output_path=None):
    """Build the analyzer's exact 13-item manifest from verified complete job shards."""
    for value, name in ((analysis_binding_sha256, 'analysis_binding_sha256'),
                        (evaluation_binding_sha256, 'evaluation_binding_sha256')):
        need(isinstance(value, str) and len(value) == 64
             and all(c in '0123456789abcdef' for c in value), 'Invalid ' + name)
    root = Path(run_dir)
    need(root.is_dir() and not root.is_symlink(), 'Formal run directory missing/unsafe')
    items = []
    for condition_id, split, count in expected_formal_jobs():
        relative = Path('raw') / condition_id / split
        folder = root / relative
        binding_path = folder / 'job_binding.json'
        raw_path = folder / 'raw_outputs.jsonl'
        complete_path = folder / 'job_complete.json'
        for path in (folder, binding_path, raw_path, complete_path):
            need(not path.is_symlink(), 'Linked manifest artifact rejected: ' + str(path))
        need(folder.is_dir() and binding_path.is_file() and raw_path.is_file() and complete_path.is_file(),
             'Formal job is incomplete: ' + condition_id + '/' + split)
        binding = read_json(binding_path)
        need(binding.get('condition_id') == condition_id and binding.get('split') == split
             and binding.get('plan_hash') == PLAN_HASH, 'Job binding identity differs')
        complete = read_json(complete_path)
        need(complete.get('status') == 'R1_RAW_GENERATION_JOB_COMPLETE'
             and complete.get('binding_sha256') == sha(binding_path)
             and complete.get('raw_outputs_sha256') == sha(raw_path)
             and complete.get('row_count') == count, 'Formal job completion receipt differs')
        raw_lines = raw_path.read_bytes().splitlines()
        need(len(raw_lines) == count, 'Formal shard row count differs')
        seen = set()
        ordered_ids = []
        for raw_line in raw_lines:
            row = parse_json_line(raw_line.decode('utf-8'))
            validate_raw_record(row, condition_id, split)
            need(row['trace_id'] not in seen, 'Formal shard has duplicate trace IDs')
            seen.add(row['trace_id'])
            ordered_ids.append(row['trace_id'])
        need(complete.get('ordered_trace_ids_sha256') == object_sha(ordered_ids),
             'Formal shard ordered IDs differ from its completion receipt')
        items.append({'condition_id': condition_id, 'split': split,
                      'path': relative.joinpath('raw_outputs.jsonl').as_posix(),
                      'sha256': sha(raw_path), 'rows': count,
                      'job_binding_sha256': sha(binding_path),
                      'job_complete_sha256': sha(complete_path)})
    manifest = {'format': 'R1_FORMAL_OUTPUT_MANIFEST_V1', 'plan_hash': PLAN_HASH,
                'analysis_binding_sha256': analysis_binding_sha256,
                'evaluation_binding_sha256': evaluation_binding_sha256, 'items': items}
    need(len(manifest['items']) == 13, 'Final manifest must include exactly 13 jobs')
    if output_path is not None:
        write_new(output_path, manifest)
    return manifest


def _normalized_eos(value):
    if type(value) is int:
        return [value]
    need(isinstance(value, (tuple, list)) and value and all(type(x) is int for x in value),
         'Loaded model EOS metadata is malformed')
    return list(value)


def gemma12b_identity_binding(model_dir, r005_report_path, source_path=GEMMA12B_SOURCE_LINUX):
    """Compute the 12B model identity value expected in the controller job binding."""
    source_hash = verify_12b_source(source_path)
    model_hash, model_files = verify_12b_model_identity(model_dir, with_files=True)
    report_path = Path(r005_report_path)
    need(report_path.is_file() and not report_path.is_symlink(), 'R0.05 report missing/unsafe')
    report = read_json(report_path)
    need(report.get('status') == 'R0_05_ENGINEERING_PREFLIGHT_PASS'
         and report.get('script_sha256') == GEMMA12B_SOURCE_SHA256
         and report.get('formal_outputs') == 0, 'Pinned R0.05 engineering evidence is not a PASS/no-output report')
    need(all(value == 'PASS' for value in report.get('checks', {}).values())
         and len(report.get('checks', {})) >= 8, 'R0.05 checks are incomplete')
    hashes = report.get('file_hashes_before')
    need(isinstance(hashes, dict) and set(hashes) == set(GEMMA12B_FILES), 'R0.05 file identity inventory differs')
    need(all(isinstance(x, str) and len(x) == 64 for x in hashes.values()), 'Malformed R0.05 file hash')
    need(all(hashes[name] == model_files[name]['sha256'] for name in GEMMA12B_FILES),
         'R0.05 recorded file hashes differ from current fully rehashed model bytes')
    return object_sha({'repository': GEMMA12B_REPO, 'revision': GEMMA12B_REVISION,
                       'source_sha256': source_hash, 'model_content_identity_sha256': model_hash,
                       'r005_report_sha256': sha(report_path),
                       'r005_source_file_hashes': hashes,
                       'r005_checks': report['checks']})


def validate_model_capacity_receipt(receipt_path, binding, expected_family):
    """Require the separately completed 512+512 native-generation engineering gate."""
    path = Path(receipt_path)
    need(path.is_file() and not path.is_symlink(), 'Generation-capacity receipt missing/unsafe')
    need(sha(path) == binding['model_generation_capacity_sha256'],
         'Generation-capacity receipt hash differs from job binding')
    receipt = read_json(path)
    need(receipt.get('format') == 'R1_GENERATION_CAPACITY_RECEIPT_V1'
         and receipt.get('status') == 'R1_GENERATION_CAPACITY_PASS',
         '512-token generation capacity was not proven by a passing receipt')
    need(receipt.get('inference_runtime_sha256') == sha(Path(__file__)),
         'Generation-capacity receipt was produced by different inference runtime bytes')
    need(receipt.get('model_family') == expected_family
         and receipt.get('model_repository') == binding['model_repository']
         and receipt.get('model_revision') == binding['model_revision']
         and receipt.get('model_identity_sha256') == binding['base_model_identity_sha256'],
         'Generation-capacity receipt belongs to a different model identity')
    if expected_family == 'gemma31b':
        weight_hashes = receipt.get('base_weight_hashes')
        need(isinstance(weight_hashes, dict) and weight_hashes
             and object_sha(weight_hashes) == receipt['model_identity_sha256'],
             '31B capacity receipt must bind the exact base weight-hash map')
    need(receipt.get('prompt_tokens') == 512 and receipt.get('max_new_tokens') == 512
         and receipt.get('forced_new_tokens') == 512
         and receipt.get('generated_tokens') == 512,
         'Generation-capacity receipt does not cover the exact 512/512 envelope')
    need(receipt.get('do_sample') is False and receipt.get('num_beams') == 1
         and receipt.get('use_cache') is True and receipt.get('strict_math_policy_passed') is True
         and receipt.get('deterministic_algorithms') is True and receipt.get('math_sdpa_only') is True,
         'Generation-capacity receipt used a different greedy/numerical policy')
    if expected_family == 'gemma31b':
        need(receipt.get('baseline_equivalent_zero_lora_noop') is True
             and receipt.get('adapter_updates') is False
             and receipt.get('zero_lora_disabled_generation_equal') is True
             and type(receipt.get('zero_lora_max_abs_logit_difference')) in (int, float)
             and math.isfinite(receipt['zero_lora_max_abs_logit_difference'])
             and receipt.get('zero_lora_logits_allclose') is True,
             '31B capacity probe did not use the no-op baseline-equivalent adapter path')
    else:
        need(expected_family == 'gemma12b' and receipt.get('no_adapter') is True,
             '12B capacity probe must use the genuinely unadapted base model')
    return receipt


def run_31b_capacity_probe(engine_module, policy_helper, ctx, capacity_prompt_path,
                           output_dir, plan_seed=101):
    """Separate 31B fresh-zero-LoRA 512/512 capacity probe using the F-bound prompt.

    This must run before formal training begins. It is engineering-only: no gold or
    paper test inputs, and its generated continuation is represented only by a hash.
    The runtime source and base-weight map are rechecked before and after the probe.
    """
    need(plan_seed == 101, 'Fresh zero-LoRA capacity probe uses the fixed baseline seed 101')
    output_dir = Path(output_dir)
    need(not output_dir.exists() and not output_dir.is_symlink(),
         '31B capacity output directory must be a new unlinked path')
    output_dir.mkdir(parents=True, exist_ok=False)
    prompt_path = Path(capacity_prompt_path)
    need(prompt_path.is_file() and not prompt_path.is_symlink(),
         'R0.12F bound capacity prompt is missing/unsafe')
    prompt_hash = sha(prompt_path)
    f_binding = ctx.get('f_binding')
    need(isinstance(f_binding, dict) and f_binding.get('capacity_prompt_sha256') == prompt_hash,
         'Capacity prompt bytes are not the exact R0.12F-bound prompt')
    prompt_row = read_json(prompt_path)
    need(prompt_row.get('trace_id') == 'ENGINEERING_ONLY_ARTIFICIAL_512_PROMPT'
         and prompt_row.get('reference_answer_used') is False
         and prompt_row.get('real_dataset_modified_or_truncated') is False
         and len(prompt_row.get('prompt_ids', [])) == 512
         and prompt_row.get('prompt_sha256_of_tokens') == object_sha(prompt_row['prompt_ids']),
         'R0.12F artificial capacity prompt schema/token hash differs')
    runtime_path = Path(engine_module.__file__)
    runtime_hash = sha(runtime_path)
    inference_runtime_hash = sha(Path(__file__))
    weight_before = {}
    for name, spec in ctx['prior31'].FILES.items():
        if name.endswith('.safetensors'):
            weight_before[name] = ctx['prior31'].verify_file(ctx['prior31'].MODEL / name, spec)
    need(weight_before == ctx['f_report'].get('weight_hashes_before'),
         '31B capacity probe base weights differ from R0.12F bound full hashes')
    base_identity = object_sha(weight_before)
    started = {'format': 'R1_GENERATION_CAPACITY_PREFLIGHT_V1',
        'status': 'R1_31B_GENERATION_CAPACITY_STARTED', 'model_family': 'gemma31b',
        'model_repository': GEMMA31B_REPO, 'model_revision': GEMMA31B_REVISION,
        'base_weight_hashes': weight_before, 'model_identity_sha256': base_identity,
        'runtime_sha256': runtime_hash, 'inference_runtime_sha256': inference_runtime_hash,
        'capacity_prompt_sha256': prompt_hash,
        'prompt_tokens': 512, 'max_new_tokens': 512, 'forced_new_tokens': 512,
        'no_adapter': False, 'baseline_equivalent_zero_lora_noop': False,
        'adapter_updates': False, 'formal_outputs': 0, 'gold_data_loaded': False,
        'capacity_is_engineering_only': True}
    write_new(output_dir / 'probe_started.json', started)
    import torch
    need(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
         'Expected an available RTX 5090 CUDA device')
    need(torch.cuda.memory_allocated(0) < 1024 ** 3,
         'Another model remains allocated; formal models must run serially')
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
         'Controller must set the bound cuBLAS workspace before importing Torch')
    runtime = None
    report = {'strict_math_probe': {}, **started}
    try:
        need(sha(runtime_path) == runtime_hash, 'Pinned 31B runtime changed before load')
        need(sha(Path(__file__)) == inference_runtime_hash,
             'Pinned inference runtime changed before capacity load')
        with policy_helper.strict_math_policy(torch, report['strict_math_probe']):
            runtime = engine_module.Runtime(ctx['plan'], ctx['prior31'], report['strict_math_probe'])
            runtime.load(seed=plan_seed, adapter_dir=None)
            # The same zero-update initialization gate as the formal unadapted path.
            zero_b = [parameter for name, parameter in runtime.trainable.items() if '.lora_B.' in name]
            need(len(zero_b) == 230 and all(torch.count_nonzero(parameter).item() == 0 for parameter in zero_b),
                 'Fresh baseline LoRA is not zero-update initialized')
            del zero_b
            noop_logit_diff = _assert_zero_adapter_noop(runtime, prompt_row['prompt_ids'], list(EOS_31B))
            generated_tokens, elapsed_seconds = _generate_forced_capacity(
                runtime, prompt_row['prompt_ids'], list(EOS_31B))
            report.update({'generated_tokens': 512,
                'generated_token_ids_sha256': object_sha(generated_tokens),
                'elapsed_seconds': elapsed_seconds, 'eos_token_ids': list(EOS_31B),
                'do_sample': False, 'num_beams': 1, 'use_cache': True,
                'strict_math_policy_passed': True, 'deterministic_algorithms': True,
                'math_sdpa_only': True, 'no_adapter': False,
                'baseline_equivalent_zero_lora_noop': True, 'adapter_updates': False,
                'zero_lora_b_modules': 230, 'zero_lora_disabled_generation_equal': True,
                'zero_lora_max_abs_logit_difference': noop_logit_diff,
                'zero_lora_logits_allclose': True})
            del generated_tokens
            runtime.release()
            runtime = None
        after_weights = {}
        for name, spec in ctx['prior31'].FILES.items():
            if name.endswith('.safetensors'):
                after_weights[name] = ctx['prior31'].verify_file(ctx['prior31'].MODEL / name, spec)
        need(after_weights == weight_before and sha(runtime_path) == runtime_hash,
             '31B base/runtime bytes changed during capacity probe')
        need(sha(Path(__file__)) == inference_runtime_hash,
             'Inference runtime changed during 31B capacity probe')
        report['base_weight_hashes_after'] = after_weights
        report['status'] = 'R1_GENERATION_CAPACITY_PASS'
        report['format'] = 'R1_GENERATION_CAPACITY_RECEIPT_V1'
        receipt_path = output_dir / 'capacity_receipt.json'
        write_new(receipt_path, report)
        return receipt_path, report
    except Exception as error:
        if runtime is not None and runtime.model is not None:
            runtime.release()
        failure = {**report, 'status': 'R1_31B_GENERATION_CAPACITY_FAILED',
                   'error_type': type(error).__name__, 'error_message': str(error)}
        write_new(output_dir / 'capacity_failure.json', failure)
        raise


def verify_31b_training_artifacts(engine_module, condition_id, seed, adapter_dir,
                                 training_receipt_path, binding):
    """Verify the exact epoch-3/update-612 adapter and completion chain on CPU."""
    unadapted = condition_id == 'gemma31b_unadapted'
    if unadapted:
        need(seed == 101 and adapter_dir is None and training_receipt_path is None,
             '31B unadapted comparator must use a fresh zero-LoRA baseline and no SFT receipt')
        need(all(binding[key] is None for key in ('adapter_model_sha256', 'adapter_config_sha256',
             'training_receipt_sha256', 'checkpoint_receipt_sha256')),
             '31B unadapted binding contains an adapter or SFT receipt')
        return {'adapter_model_sha256': None, 'adapter_config_sha256': None,
                'training_receipt_sha256': None, 'checkpoint_receipt_sha256': None}
    need(condition_id == 'gemma31b_sft_seed' + str(seed) and seed in (101, 102, 103),
         'SFT condition seed differs from its immutable condition ID')
    adapter = Path(adapter_dir)
    need(adapter.name == 'adapter' and adapter.parent.name == 'update_0612'
         and adapter.parent.parent.name == 'checkpoints',
         'SFT loader must receive only the final epoch-3/update-612 adapter directory')
    need(adapter.is_dir() and not any(path.is_symlink() for path in (adapter, *adapter.parents)),
         'SFT adapter directory is missing or contains a symlink path')
    checkpoint_dir = adapter.parent
    checkpoint_receipt_path = checkpoint_dir / 'checkpoint_complete.json'
    training_receipt_path = Path(training_receipt_path)
    need(training_receipt_path.name == 'training_complete.json'
         and training_receipt_path.is_file()
         and not any(path.is_symlink() for path in (training_receipt_path, *training_receipt_path.parents)),
         'SFT training completion receipt is missing/unsafe')
    training_root = training_receipt_path.parent
    training_report_path = training_root / 'training_report.json'
    need(training_report_path.is_file() and not training_report_path.is_symlink(),
         'SFT final training report is missing/unsafe')
    receipt = read_json(training_receipt_path)
    report = read_json(training_report_path)
    need(receipt.get('status') == 'R1_FORMAL_SEED_TRAINED_FINAL_EPOCH3'
         and receipt.get('seed') == seed and receipt.get('plan_hash') == PLAN_HASH
         and receipt.get('formal_outputs_generated') == 0,
         'SFT completion receipt is not a successful epoch-3/no-evaluation run')
    need(report.get('status') == 'R1_FORMAL_SEED_TRAINED_FINAL_EPOCH3'
         and report.get('seed') == seed and report.get('plan_hash') == PLAN_HASH
         and report.get('completed_updates') == 612
         and report.get('final_checkpoint') == 'checkpoints/update_0612',
         'SFT report is not the prescribed final checkpoint')
    checkpoints = report.get('checkpoints')
    need(isinstance(checkpoints, list) and checkpoints, 'SFT checkpoint history missing')
    final = checkpoints[-1]
    need(final.get('update') == 612 and final.get('epoch') == 3
         and final.get('path') == 'update_0612', 'Final SFT checkpoint is not epoch 3/update 612')
    manifest, metadata = engine_module.inspect_checkpoint(
        checkpoint_dir, read_json(checkpoint_receipt_path).get('binding'), PLAN_HASH)
    need(manifest.get('status') == 'R0_12F_TRAINING_CHECKPOINT_COMPLETE'
         and manifest.get('seed') == seed and manifest.get('completed_updates') == 612
         and metadata.get('seed') == seed and metadata.get('completed_updates') == 612
         and manifest.get('cursor', {}).get('next_epoch') is None,
         'Final R0.12F checkpoint receipt does not certify the final prescribed update')
    need(final.get('manifest_sha256') == sha(checkpoint_receipt_path),
         'Training report does not bind the final checkpoint receipt bytes')
    files = receipt.get('files_sha256')
    need(isinstance(files, dict), 'Training completion receipt lacks its file inventory')
    rel_checkpoint = Path('checkpoints/update_0612')
    adapter_weight_path = adapter / 'adapter_model.safetensors'
    adapter_config_path = adapter / 'adapter_config.json'
    need(adapter_weight_path.is_file() and not adapter_weight_path.is_symlink()
         and adapter_config_path.is_file() and not adapter_config_path.is_symlink(),
         'Final safe adapter weights/config are missing')
    current = {
        'adapter_model_sha256': sha(adapter_weight_path),
        'adapter_config_sha256': sha(adapter_config_path),
        'training_receipt_sha256': sha(training_receipt_path),
        'checkpoint_receipt_sha256': sha(checkpoint_receipt_path),
    }
    expected_paths = {
        'training_report.json': sha(training_report_path),
        (rel_checkpoint / 'checkpoint_complete.json').as_posix(): current['checkpoint_receipt_sha256'],
        (rel_checkpoint / 'adapter/adapter_model.safetensors').as_posix(): current['adapter_model_sha256'],
        (rel_checkpoint / 'adapter/adapter_config.json').as_posix(): current['adapter_config_sha256'],
    }
    for relative, actual in expected_paths.items():
        need(files.get(relative) == actual, 'Training completion receipt does not bind ' + relative)
    for key, actual in current.items():
        need(binding[key] == actual, 'Per-job binding differs from final SFT artifact: ' + key)
    return current


def verify_31b_condition_identity(engine_module, ctx, condition_id, seed,
                                 adapter_dir, training_receipt_path, binding):
    prior31 = ctx['prior31']
    expected_weights = ctx['f_report']['weight_hashes_before']
    need(isinstance(expected_weights, dict) and expected_weights,
         'R0.12F bound full-weight hash map is missing')
    actual_weights = {}
    for name, spec in prior31.FILES.items():
        if name.endswith('.safetensors'):
            actual_weights[name] = prior31.verify_file(prior31.MODEL / name, spec)
    need(actual_weights == expected_weights,
         'Current 31B base-weight bytes differ from the bound R0.12F weight map')
    base_identity = object_sha(actual_weights)
    need(binding['base_model_identity_sha256'] == base_identity,
         'Job binding base-model identity differs from the R0.12F weight map')
    adapter_identity = verify_31b_training_artifacts(
        engine_module, condition_id, seed, adapter_dir, training_receipt_path, binding)
    model_identity = object_sha({'condition_id': condition_id,
        'repository': GEMMA31B_REPO, 'revision': GEMMA31B_REVISION,
        'base_weight_hashes': actual_weights, 'adapter_artifacts': adapter_identity})
    need(binding['model_identity_sha256'] == model_identity,
         'Job model/adapter/training identity hash differs from the verified artifacts')
    return {'base_weight_hashes': actual_weights,
            'base_model_identity_sha256': base_identity,
            'model_identity_sha256': model_identity,
            **adapter_identity}


class Gemma12BEvaluationRuntime:
    """Single-model evaluation backend; no LoRA module or optimizer is created."""
    def __init__(self, torch, model, tokenizer, policy_helper):
        self._torch, self.model, self.tokenizer = torch, model, tokenizer
        self.policy_helper = policy_helper

    def _require_execution_policy(self):
        flags = self.policy_helper.policy_flags(self._torch)
        self.policy_helper.require_candidate_flags(flags)

    def release(self):
        import gc
        self.model = None
        self.tokenizer = None
        gc.collect()
        self._torch.cuda.empty_cache()
        self._torch.cuda.synchronize()
        need(self._torch.cuda.memory_allocated(0) < 1024 ** 3,
             '12B runtime still has live CUDA allocations after release')


def _load_12b_evaluation_model(torch, model_dir):
    """Exact local 12B base loader, adapted from the hash-pinned R0.05 `load()`.

    R0.11 schedules this model only as an unadapted N1 comparator. It deliberately
    does not create or load the R0.05 engineering LoRA or any task adapter.
    """
    from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma4UnifiedForConditionalGeneration
    from peft import prepare_model_for_kbit_training
    model, diagnostics = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map={'': 0}, attn_implementation='sdpa', output_loading_info=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        need(not diagnostics.get(key), '12B model loading diagnostics are not clean: ' + key)
    need(model.config.model_type == 'gemma4_unified' and getattr(model, 'is_loaded_in_4bit', False),
         'Loaded 12B architecture/quantization differs from pinned R0.05')
    cfg = model.config.get_text_config()
    need(cfg.num_hidden_layers == 48 and cfg.attention_k_eq_v and cfg.num_kv_shared_layers == 0,
         'Loaded 12B text architecture differs from pinned R0.05')
    need(all(parameter.device.type == 'cuda' for parameter in model.parameters()),
         '12B model unexpectedly has CPU/disk/meta parameters')
    generation_eos = _normalized_eos(model.generation_config.eos_token_id)
    model.eval()
    model = prepare_model_for_kbit_training(
        model, activation_checkpointing_kwargs={'use_reentrant': False})
    model.eval()
    need(all(not parameter.requires_grad for parameter in model.parameters()),
         'Unadapted 12B comparator unexpectedly has trainable parameters')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    need(tokenizer.pad_token_id == 0 and tokenizer.bos_token_id == 2,
         'Loaded 12B tokenizer special IDs differ from R0.05')
    return model, tokenizer, generation_eos


def _build_12b_capacity_prompt(tokenizer):
    """Render a synthetic nonthinking chat prompt with exactly 512 input tokens."""
    system = 'Follow the message and return a short JSON object. This is a synthetic capacity probe.'
    fixed = 'Capacity probe. The following repeated harmless text only fills the input budget: '
    def make(repetitions):
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': fixed + ('x ' * repetitions)}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = list(tokenizer(rendered, add_special_tokens=False, truncation=False)['input_ids'])
        direct = list(tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
            truncation=False))
        need(ids == direct, '12B capacity prompt direct/two-stage tokenization mismatch')
        return ids
    low, high = 0, 1
    while high <= 10000 and len(make(high)) < DECODER['input_cap']:
        low, high = high, high * 2
    need(high <= 10000, 'Could not fill the 512-token capacity prompt safely')
    while low < high:
        middle = (low + high) // 2
        if len(make(middle)) < DECODER['input_cap']:
            low = middle + 1
        else:
            high = middle
    for repetitions in range(max(0, low - 16), low + 17):
        ids = make(repetitions)
        if len(ids) == DECODER['input_cap']:
            need(ids[0] == 2 and ids.count(2) == 1, 'Capacity prompt BOS differs')
            return ids
    raise RuntimeError('Tokenizer could not render an exact 512-token prompt; capacity gate fails closed')


def _capacity_generation_config(config_class, eos_ids):
    config = config_class(do_sample=False, num_beams=1, max_new_tokens=512,
        min_new_tokens=512, use_cache=True, bos_token_id=2,
        eos_token_id=list(eos_ids), pad_token_id=0,
        return_dict_in_generate=False, output_scores=False)
    for name in ('temperature', 'top_k', 'top_p', 'typical_p', 'min_p',
                 'epsilon_cutoff', 'eta_cutoff'):
        if hasattr(config, name):
            setattr(config, name, None)
    need(config.do_sample is False and config.max_new_tokens == 512
         and config.min_new_tokens == 512 and list(config.eos_token_id) == list(eos_ids),
         'Capacity probe must force exactly the frozen 512-new-token envelope')
    return config


def _generate_forced_capacity(runtime, prompt_ids, eos_ids):
    """Greedy helper for engineered 512-input/512-output probes only."""
    torch = runtime._torch
    need(len(prompt_ids) == 512, 'Capacity prompt must contain exactly 512 tokens')
    from transformers import GenerationConfig
    generation = _capacity_generation_config(GenerationConfig, eos_ids)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device='cuda:0')
    attention = torch.ones_like(ids)
    runtime.model.eval()
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = runtime.model.generate(input_ids=ids, attention_mask=attention,
                                        generation_config=generation)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    need(output.ndim == 2 and output.shape[0] == 1
         and output.shape[1] == len(prompt_ids) + 512,
         'Capacity probe failed to force exactly 512 new tokens')
    token_ids = output[0, len(prompt_ids):].tolist()
    need(len(token_ids) == 512, 'Capacity probe token span differs')
    del output, ids, attention
    return token_ids, elapsed


def _assert_zero_adapter_noop(runtime, prompt_ids, eos_ids):
    """Compare fresh zero-LoRA active/disabled logits and a greedy token trace."""
    torch = runtime._torch
    from transformers import GenerationConfig
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=24,
        min_new_tokens=0, use_cache=True, bos_token_id=2,
        eos_token_id=list(eos_ids), pad_token_id=0,
        return_dict_in_generate=False, output_scores=False)
    for name in ('temperature', 'top_k', 'top_p', 'typical_p', 'min_p',
                 'epsilon_cutoff', 'eta_cutoff'):
        if hasattr(config, name):
            setattr(config, name, None)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device='cuda:0')
    attention = torch.ones_like(ids)
    def capture():
        runtime.model.eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = runtime.model(input_ids=ids, attention_mask=attention, use_cache=False,
                logits_to_keep=1, return_dict=True).logits[:, -1, :].float().cpu().clone()
            output = runtime.model.generate(input_ids=ids, attention_mask=attention,
                                            generation_config=config)
        return logits, output[0, len(prompt_ids):].tolist()
    torch.cuda.synchronize()
    active = capture()
    with runtime.model.disable_adapter():
        disabled = capture()
    torch.cuda.synchronize()
    need(torch.isfinite(active[0]).all().item() and torch.isfinite(disabled[0]).all().item(),
         'Zero-LoRA no-op comparison produced nonfinite logits')
    need(active[1] == disabled[1], 'Zero-LoRA generated tokens differ from adapter-disabled base')
    max_logit_diff = float((active[0] - disabled[0]).abs().max().item())
    need(torch.allclose(active[0], disabled[0], atol=1e-4, rtol=1e-5),
         'Zero-LoRA logits differ from adapter-disabled base')
    del ids, attention, active, disabled
    return max_logit_diff


def run_12b_capacity_probe(policy_helper, model_dir, r005_report_path, source_path,
                           output_dir):
    """Separate no-adapter 512-input/512-output memory probe; never a formal score."""
    source_hash = verify_12b_source(source_path)
    model_identity = gemma12b_identity_binding(model_dir, r005_report_path, source_path)
    inference_runtime_hash = sha(Path(__file__))
    output_dir = Path(output_dir)
    need(not output_dir.exists() and not output_dir.is_symlink(),
         'Capacity output directory must be a new unlinked path')
    output_dir.mkdir(parents=True, exist_ok=False)
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_HUB_DISABLE_TELEMETRY': '1', 'USE_HUB_KERNELS': '0',
                       'TOKENIZERS_PARALLELISM': 'false'}.items():
        os.environ[key] = value
    report = {'format': 'R1_12B_GENERATION_CAPACITY_PREFLIGHT_V1',
              'status': 'R1_12B_GENERATION_CAPACITY_STARTED',
              'model_repository': GEMMA12B_REPO, 'model_revision': GEMMA12B_REVISION,
              'source_sha256': source_hash, 'model_identity_sha256': model_identity,
              'inference_runtime_sha256': inference_runtime_hash,
              'no_adapter': True,
              'formal_outputs': 0, 'gold_data_loaded': False}
    write_new(output_dir / 'probe_started.json', report)
    runtime = None
    try:
        import torch
        from importlib import metadata
        versions = {name: metadata.version(name) for name in GEMMA12B_VERSIONS}
        need(versions == GEMMA12B_VERSIONS, '12B environment versions differ from pinned R0.05')
        need(Path(sys.prefix).resolve() == REVISION_ENV_LINUX.resolve(strict=True),
             'Run 12B capacity probe only in the pinned revision_env_v1')
        need(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
             'Expected an available RTX 5090 CUDA device')
        need(torch.cuda.memory_allocated(0) < 1024 ** 3, 'Another model is still loaded; run models serially')
        need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
             'Controller must set the strict cuBLAS workspace policy before importing Torch')
        report['environment_versions'] = versions
        need(sha(Path(__file__)) == inference_runtime_hash,
             'Pinned inference runtime changed before 12B capacity load')
        need(verify_12b_source(source_path) == source_hash, 'R0.05 source changed before capacity load')
        need(gemma12b_identity_binding(model_dir, r005_report_path, source_path) == model_identity,
             '12B model identity changed before capacity load')
        with policy_helper.strict_math_policy(torch, report):
            model, tokenizer, eos_ids = _load_12b_evaluation_model(torch, model_dir)
            prompt_ids = _build_12b_capacity_prompt(tokenizer)
            ids = torch.tensor([prompt_ids], dtype=torch.long, device='cuda:0')
            attention = torch.ones_like(ids)
            generation = _capacity_generation_config(
                __import__('transformers').GenerationConfig, eos_ids)
            runtime = Gemma12BEvaluationRuntime(torch, model, tokenizer, policy_helper)
            del model, tokenizer
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generated = runtime.model.generate(input_ids=ids, attention_mask=attention,
                                                   generation_config=generation)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            need(generated.ndim == 2 and generated.shape[0] == 1
                 and generated.shape[1] == len(prompt_ids) + 512,
                 '12B forced capacity generation did not produce exactly 512 new tokens')
            token_ids = generated[0, len(prompt_ids):].tolist()
            report.update({'model_repository': GEMMA12B_REPO, 'model_revision': GEMMA12B_REVISION,
                           'prompt_tokens': len(prompt_ids), 'max_new_tokens': 512,
                           'forced_new_tokens': 512, 'generated_tokens': len(token_ids),
                           'eos_token_ids': eos_ids, 'elapsed_seconds': elapsed,
                           'generated_token_ids_sha256': object_sha(token_ids),
                           'model_family': 'gemma12b',
                           'capacity_is_engineering_only': True, 'do_sample': False,
                           'num_beams': 1, 'use_cache': True,
                           'strict_math_policy_passed': True, 'deterministic_algorithms': True,
                           'math_sdpa_only': True})
            del generated, ids, attention
            runtime.release()
            runtime = None
        need(gemma12b_identity_binding(model_dir, r005_report_path, source_path) == model_identity,
             '12B model identity changed during capacity generation')
        need(verify_12b_source(source_path) == source_hash, 'R0.05 source changed during capacity generation')
        need(sha(Path(__file__)) == inference_runtime_hash,
             'Inference runtime changed during 12B capacity probe')
        report['status'] = 'R1_GENERATION_CAPACITY_PASS'
        report['format'] = 'R1_GENERATION_CAPACITY_RECEIPT_V1'
        report_path = output_dir / 'capacity_receipt.json'
        write_new(report_path, report)
        return report_path, report
    except Exception as error:
        if runtime is not None and runtime.model is not None:
            runtime.release()
        report.update({'status': 'R1_12B_GENERATION_CAPACITY_FAILED',
                       'error_type': type(error).__name__, 'error_message': str(error)})
        write_new(output_dir / 'capacity_failure.json', report)
        raise


def run_12b_job(policy_helper, model_dir, r005_report_path, source_path,
                capacity_receipt_path, inputs, binding, folder):
    """Run the only planned 12B job (unadapted, N1, 768 inputs), serially.

    CPU-side hashes, binding and resumable prefix are fully checked before importing
    Torch or constructing the model. The complete model payload is rehashed both
    before load and after release because this is the only 12B job in the plan.
    """
    condition_id, split = binding['condition_id'], binding['split']
    need(condition_id == 'gemma12b_unadapted' and split == 'n1_structural',
         'R0.11 permits only gemma12b_unadapted × n1_structural')
    preflight = preflight_bound_jsonl_job(folder, binding, inputs)
    if preflight['complete']:
        return preflight['receipt']
    if preflight['next_offset'] == SPLIT_COUNTS[split]:
        return run_bound_jsonl_job(folder, binding, inputs,
                                   lambda _row: (_ for _ in ()).throw(AssertionError('unexpected generation')))
    source_hash = verify_12b_source(source_path)
    identity_hash = gemma12b_identity_binding(model_dir, r005_report_path, source_path)
    need(binding['model_identity_sha256'] == identity_hash,
         '12B model/source/R0.05 evidence identity differs from pre-generation binding')
    need(binding['base_model_identity_sha256'] == identity_hash,
         '12B base/model identity differs; its only condition is unadapted')
    capacity = validate_model_capacity_receipt(capacity_receipt_path, binding, 'gemma12b')
    need(capacity.get('source_sha256') == source_hash,
         '12B capacity receipt was not produced by the pinned R0.05 loader source')
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_HUB_DISABLE_TELEMETRY': '1', 'USE_HUB_KERNELS': '0',
                       'TOKENIZERS_PARALLELISM': 'false'}.items():
        os.environ[key] = value
    import torch
    from importlib import metadata
    need({name: metadata.version(name) for name in GEMMA12B_VERSIONS} == GEMMA12B_VERSIONS,
         '12B formal inference environment versions differ from pinned R0.05')
    need(Path(sys.prefix).resolve() == REVISION_ENV_LINUX.resolve(strict=True),
         '12B formal inference requires revision_env_v1')
    need(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
         'Expected an available RTX 5090 CUDA device')
    need(torch.cuda.memory_allocated(0) < 1024 ** 3, 'Another model remains loaded; models must run serially')
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
         'Controller must set the bound cuBLAS workspace policy before importing Torch')
    runtime = None
    with policy_helper.strict_math_policy(torch, {}):
        try:
            # Recheck after entering the numerical policy and immediately before model load.
            need(verify_12b_source(source_path) == source_hash, 'R0.05 source changed before load')
            need(gemma12b_identity_binding(model_dir, r005_report_path, source_path) == identity_hash,
                 '12B identity changed before load')
            model, tokenizer, loaded_eos = _load_12b_evaluation_model(torch, model_dir)
            need(loaded_eos == binding['eos_token_ids'],
                 'Loaded 12B EOS differs from hash-bound evaluation identity')
            runtime = Gemma12BEvaluationRuntime(torch, model, tokenizer, policy_helper)
            del model, tokenizer
            def generate(row):
                return greedy_generate_one(runtime, runtime.tokenizer, row, loaded_eos,
                                           condition_id, split)
            receipt = run_bound_jsonl_job(folder, binding, inputs, generate)
        finally:
            if runtime is not None and runtime.model is not None:
                runtime.release()
            need(verify_12b_source(source_path) == source_hash,
                 'R0.05 source bytes changed during 12B generation')
            after_identity = gemma12b_identity_binding(model_dir, r005_report_path, source_path)
            need(after_identity == identity_hash, '12B model/receipt/R0.05 evidence changed during generation')
    return receipt


def self_test():
    import sys
    import tempfile
    torch_was_loaded = 'torch' in sys.modules
    tests = 0
    def check(condition, message):
        nonlocal tests
        need(condition, message)
        tests += 1
    class FakeGenerationConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.temperature, self.top_k, self.top_p = 0.7, 50, 0.9
            self.typical_p, self.min_p = 1.0, 0.0
            self.epsilon_cutoff, self.eta_cutoff = 0.0, 0.0
    config = make_greedy_generation_config(FakeGenerationConfig, list(EOS_31B))
    check(config.do_sample is False and config.temperature is None and config.top_k is None,
          'Greedy config sampling-only cleanup')
    check(config.max_new_tokens == 512 and config.pad_token_id == 0, 'Greedy config frozen budget')
    check(expected_formal_jobs()[-1] == ('gemma12b_unadapted', 'n1_structural', 768),
          '12B schedule fixture')
    check(len(expected_formal_jobs()) == 13 and sum(x[2] for x in expected_formal_jobs()) == 10080,
          '13-job plan arithmetic')
    check(RAW_SCHEMA_SHA256 == hashlib.sha256(json.dumps(
        RAW_SCHEMA_CONTRACT, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'Canonical analyzer schema hash')

    class FakeAuditor:
        @staticmethod
        def render_prompt(_tokenizer, messages, thinking=False):
            need(thinking is False, 'Fake auditor must receive nonthinking setting')
            rendered = messages[0]['content'] + '\n' + messages[1]['content']
            return rendered, [2, 19 + (len(rendered) % 17)]
    source_rows, token_checks = [], []
    for i in range(SPLIT_COUNTS['test_id']):
        messages = [{'role': 'system', 'content': 'system'} if i % 2 == 0 else
                    {'role': 'system', 'content': 'system'},
                    {'role': 'user', 'content': f'input-{i}'},
                    {'role': 'assistant', 'content': '{"gold":true}'}]
        source = {'trace_id': f'trace-{i}', 'protocol_id': f'protocol-{i//12}',
                  'pair_id': f'pair-{i//2}', 'messages': messages,
                  'gold': {'is_valid': True}, 'gold_text': 'must-not-leak'}
        rendered, ids = FakeAuditor.render_prompt(None, messages[:2], thinking=False)
        token_checks.append({'trace_id': source['trace_id'], 'protocol_id': source['protocol_id'],
            'split': 'test_id', 'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
            'prompt_token_sha256': object_sha(ids), 'lengths': {'prompt': len(ids)}})
        source_rows.append(source)
    prepared = prepare_model_split_inputs(source_rows, token_checks, 'gemma31b', 'test_id',
                                         None, FakeAuditor)
    check(len(prepared) == 360, 'Prompt preparation fixed denominator')
    check(all(set(row) == {'trace_id', 'protocol_id', 'pair_id', 'prompt_ids', 'prompt_token_sha256'}
              for row in prepared), 'Prompt-only output schema')
    check(all('gold' not in row and 'gold_text' not in row for row in prepared), 'Gold excluded from inference rows')

    evidence = {
        'f_preflight_receipt_sha256': '1' * 64, 'f_preflight_binding_sha256': '2' * 64,
        'numerical_policy_amendment_sha256': '3' * 64,
        'implementation_sha256': {'runner.py': '4' * 64},
        'analyzer_contract_sha256': RAW_SCHEMA_SHA256, 'source_guard_sha256': '5' * 64,
        'analysis_binding_sha256': '6' * 64, 'evaluation_binding_sha256': '7' * 64,
    }
    binding = make_job_binding(condition_id='gemma31b_unadapted', split='test_id',
        eos_token_ids=list(EOS_31B), inputs=prepared, evidence=evidence,
        model_identity_sha256='8' * 64, base_model_identity_sha256='9' * 64,
        model_generation_capacity_sha256='a' * 64)
    check(binding['ordered_input_sha256'] == input_order_sha(prepared), 'Per-job input-order binding')
    check(binding['analysis_binding_sha256'] == evidence['analysis_binding_sha256'], 'Analysis-binding hash')

    token_hit_input = prepared[0]
    limit_record = canonical_record('gemma31b_unadapted', 'test_id', token_hit_input,
        [55] * DECODER['max_new_tokens'], 'x' * DECODER['max_new_tokens'], 0.1, list(EOS_31B))
    check(limit_record['token_limit_hit'] is True and limit_record['eos_token_id'] is None,
          '512-token limit detection')
    empty_record = canonical_record('gemma31b_unadapted', 'test_id', token_hit_input,
        [], '', 0.0, list(EOS_31B))
    check(empty_record['status'] == 'generated' and empty_record['raw_prediction'] == '',
          'Empty model completion retained as generated outcome')
    immediate_eos = canonical_record('gemma31b_unadapted', 'test_id', token_hit_input,
        [EOS_31B[0]], '<|turn|>', 0.0, list(EOS_31B))
    check(immediate_eos['status'] == 'generated' and immediate_eos['eos_token_id'] == EOS_31B[0]
          and immediate_eos['token_limit_hit'] is False,
          'Immediate EOS retained as a generated outcome')
    failure = generation_error_record('gemma31b_unadapted', 'test_id', prepared[1], RuntimeError('fixture'))
    validate_raw_record(failure, 'gemma31b_unadapted', 'test_id')
    check(failure['raw_prediction'] is None and failure['status'] == 'generation_error',
          'Technical generation error retained without invented output')

    corrupted = dict(prepared[0])
    corrupted['prompt_token_sha256'] = '0' * 64
    rejected = False
    try:
        validate_input_rows([corrupted] + prepared[1:], 'test_id')
    except RuntimeError:
        rejected = True
    check(rejected, 'Bad token hash rejected')
    extra = dict(prepared[0], gold={'is_valid': True})
    rejected = False
    try:
        validate_input_rows([extra] + prepared[1:], 'test_id')
    except RuntimeError:
        rejected = True
    check(rejected, 'Gold-bearing inference input rejected')

    with tempfile.TemporaryDirectory(prefix='r013_cpu_selftest_') as temp:
        root = Path(temp)
        weight_hashes = {'model-00001-of-00001.safetensors': '1' * 64}
        capacity_cases = (
            ('gemma31b', GEMMA31B_REPO, GEMMA31B_REVISION,
             object_sha(weight_hashes),
             {'base_weight_hashes': weight_hashes, 'baseline_equivalent_zero_lora_noop': True,
              'adapter_updates': False, 'zero_lora_disabled_generation_equal': True,
              'zero_lora_max_abs_logit_difference': 0.0, 'zero_lora_logits_allclose': True}),
            ('gemma12b', GEMMA12B_REPO, GEMMA12B_REVISION, '8' * 64,
             {'no_adapter': True}),
        )
        for family, repository, revision, identity, extra in capacity_cases:
            receipt_path = root / f'{family}_capacity_receipt.json'
            receipt = {'format': 'R1_GENERATION_CAPACITY_RECEIPT_V1',
                'status': 'R1_GENERATION_CAPACITY_PASS', 'model_family': family,
                'model_repository': repository, 'model_revision': revision,
                'model_identity_sha256': identity,
                'inference_runtime_sha256': sha(Path(__file__)),
                'prompt_tokens': 512, 'max_new_tokens': 512, 'forced_new_tokens': 512,
                'generated_tokens': 512, 'do_sample': False, 'num_beams': 1,
                'use_cache': True, 'strict_math_policy_passed': True,
                'deterministic_algorithms': True, 'math_sdpa_only': True, **extra}
            write_new(receipt_path, receipt)
            case_binding = dict(binding,
                model_generation_capacity_sha256=sha(receipt_path),
                model_repository=repository, model_revision=revision,
                model_identity_sha256=identity, base_model_identity_sha256=identity)
            check(validate_model_capacity_receipt(receipt_path, case_binding, family) == receipt,
                  f'{family} capacity receipt accepts bound inference implementation')

            bad_path = root / f'{family}_capacity_wrong_runtime.json'
            write_new(bad_path, {**receipt, 'inference_runtime_sha256': '0' * 64})
            bad_binding = dict(case_binding, model_generation_capacity_sha256=sha(bad_path))
            rejected = False
            try:
                validate_model_capacity_receipt(bad_path, bad_binding, family)
            except RuntimeError:
                rejected = True
            check(rejected, f'{family} capacity receipt rejects a mismatched inference implementation')

        target = root / 'job_complete'
        def generator(row):
            return canonical_record(binding['condition_id'], binding['split'], row,
                                    [31, 1], '{"ok":true}', 0.01, list(EOS_31B))
        complete = run_bound_jsonl_job(target, binding, prepared, generator)
        check(complete['row_count'] == 360, 'Completed job row count')
        check(verify_existing_rows(target / 'raw_outputs.jsonl', binding, prepared) == 360,
              'Completed job exact row verification')
        check(run_bound_jsonl_job(target, binding, prepared, generator) == complete,
              'Completed job does not regenerate or overwrite')

        partial = root / 'job_resume'
        partial.mkdir()
        write_new(partial / 'job_binding.json', binding)
        first_rows = [generator(row) for row in prepared[:3]]
        with (partial / 'raw_outputs.jsonl').open('xb') as stream:
            for row in first_rows:
                stream.write((stable(row) + '\n').encode())
        state = preflight_bound_jsonl_job(partial, binding, prepared)
        check(state['next_offset'] == 3 and state['complete'] is False,
              'Verified partial prefix resume offset')
        resumed = run_bound_jsonl_job(partial, binding, prepared, generator)
        check(resumed['row_count'] == 360, 'Partial job resumes to fixed denominator')

        manifest_root = root / 'manifest_fixture'
        manifest_root.mkdir()
        manifest_binding_hash = 'b' * 64
        manifest_analysis_hash = 'c' * 64
        for job_index, (condition_id, split, count) in enumerate(expected_formal_jobs()):
            job_folder = manifest_root / 'raw' / condition_id / split
            job_folder.mkdir(parents=True)
            fake_binding = {'condition_id': condition_id, 'split': split, 'plan_hash': PLAN_HASH}
            write_new(job_folder / 'job_binding.json', fake_binding)
            shard = job_folder / 'raw_outputs.jsonl'
            ordered = []
            with shard.open('xb') as stream:
                for index in range(count):
                    trace_id = f'm{job_index:02d}_trace{index:04d}'
                    ordered.append(trace_id)
                    row = {'schema_version': RAW_SCHEMA_VERSION, 'condition_id': condition_id,
                        'split': split, 'trace_id': trace_id, 'protocol_id': f'm{job_index:02d}_p{index//2:04d}',
                        'pair_id': f'm{job_index:02d}_pair{index//2:04d}', 'raw_prediction': '',
                        'generated_token_ids': [], 'token_limit_hit': False, 'latency_seconds': 0.0,
                        'eos_token_id': None, 'status': 'generated', 'error_type': None, 'error_message': None}
                    validate_raw_record(row, condition_id, split)
                    stream.write((stable(row) + '\n').encode('utf-8'))
            write_new(job_folder / 'job_complete.json', {
                'status': 'R1_RAW_GENERATION_JOB_COMPLETE',
                'binding_sha256': sha(job_folder / 'job_binding.json'),
                'raw_outputs_sha256': sha(shard), 'row_count': count,
                'ordered_trace_ids_sha256': object_sha(ordered)})
        manifest = build_formal_output_manifest(manifest_root, manifest_analysis_hash,
                                                manifest_binding_hash)
        check(manifest['format'] == 'R1_FORMAL_OUTPUT_MANIFEST_V1' and len(manifest['items']) == 13,
              '13-item manifest format/count')
        check(sum(item['rows'] for item in manifest['items']) == 10080,
              'Manifest formal output total')
        check(all(set(item) == {'condition_id', 'split', 'path', 'sha256', 'rows',
                                    'job_binding_sha256', 'job_complete_sha256'}
                  for item in manifest['items']), 'Manifest per-shard hash fields')
        check(manifest['items'][-1]['condition_id'] == 'gemma12b_unadapted'
              and manifest['items'][-1]['split'] == 'n1_structural', 'Manifest final 12B job order')
        bad_receipt = manifest_root / 'raw' / 'gemma12b_unadapted' / 'n1_structural' / 'job_complete.json'
        bad_receipt.write_text('{"status":"R1_RAW_GENERATION_JOB_COMPLETE","row_count":1}\n', encoding='utf-8')
        rejected = False
        try:
            build_formal_output_manifest(manifest_root, manifest_analysis_hash, manifest_binding_hash)
        except RuntimeError:
            rejected = True
        check(rejected, 'Manifest rejects an altered job receipt')

        failed_folder = root / 'job_error'
        def fail_once(_row):
            raise RuntimeError('synthetic technical failure')
        rejected = False
        try:
            run_bound_jsonl_job(failed_folder, binding, prepared, fail_once)
        except RuntimeError:
            rejected = True
        check(rejected and (failed_folder / 'raw_outputs.jsonl').is_file(),
              'Technical failure row retained')
        rejected = False
        try:
            preflight_bound_jsonl_job(failed_folder, binding, prepared)
        except RuntimeError:
            rejected = True
        check(rejected, 'Technical failure blocks implicit retry')

        changed = dict(binding, evaluation_binding_sha256='f' * 64)
        rejected = False
        try:
            preflight_bound_jsonl_job(target, changed, prepared)
        except RuntimeError:
            rejected = True
        check(rejected, 'Changed evaluation binding blocks resume')
    check(('torch' in sys.modules) is torch_was_loaded, 'CPU tests must not import Torch')
    print(f'R1_INFERENCE_RUNTIME_SELF_TESTS_PASS ({tests} constructed CPU cases; no model loaded)')


if __name__ == '__main__':
    self_test()
