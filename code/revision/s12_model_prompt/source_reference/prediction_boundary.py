"""Audited decoding boundary for R1; never repairs JSON or changes raw records.

Only the final generated EOS token may be omitted from the string passed to the
unchanged scorers. All token IDs and the complete decoded original remain saved.
No model weights are loaded by this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


VERSION = 'R1_SINGLE_TERMINAL_EOS_BOUNDARY_V1'
METHOD = 'verify full decode; remove exactly one recorded final allowed EOS token; decode remaining IDs unchanged'
DECODE_KWARGS = {'skip_special_tokens': False, 'clean_up_tokenization_spaces': False}
MODELS = {
    'gemma12b': {'folder': 'gemma-4-12B-it-43c9d014',
                'repository': 'google/gemma-4-12B-it',
                'revision': '43c9d014b231474fa7212dbb48a762566c2b255d',
                'model_type': 'gemma4_unified',
                'architecture': 'Gemma4UnifiedForConditionalGeneration'},
    'gemma31b': {'folder': 'gemma-4-31B-it-842da379',
                'repository': 'google/gemma-4-31B-it',
                'revision': '842da3794eaa0b77d5f08bae87a17459d91ff475',
                'model_type': 'gemma4',
                'architecture': 'Gemma4ForConditionalGeneration'},
}
CONDITIONS = {
    'gemma12b_unadapted': 'gemma12b',
    'gemma31b_unadapted': 'gemma31b',
    'gemma31b_sft_seed101': 'gemma31b',
    'gemma31b_sft_seed102': 'gemma31b',
    'gemma31b_sft_seed103': 'gemma31b',
}
REQUIRED_FILES = ('config.json', 'generation_config.json', 'tokenizer.json',
                  'tokenizer_config.json', 'chat_template.jinja')
OPTIONAL_FILES = ('special_tokens_map.json', 'added_tokens.json', 'tokenizer.model',
                  'vocab.json', 'merges.txt', 'processor_config.json')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def object_sha(value):
    return hashlib.sha256(stable(value).encode('utf-8')).hexdigest()


def text_sha(value):
    return None if value is None else hashlib.sha256(value.encode('utf-8')).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _safe_file(path):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         'Missing or linked prediction-boundary metadata: ' + str(path))
    return path.resolve(strict=True)


def _verified_model_files(root, family, guard):
    folder = Path(root) / 'models' / MODELS[family]['folder']
    names = list(REQUIRED_FILES) + [name for name in OPTIONAL_FILES if (folder / name).exists()]
    hashes = {}
    for name in names:
        path = _safe_file(folder / name)
        actual = sha_file(path)
        need(guard.get(str(path)) == actual,
             'Tokenizer metadata is not the exact source-guarded file: ' + str(path))
        hashes[name] = actual
    return folder.resolve(strict=True), hashes


def _load_spec_and_tokenizers(root, source_guard):
    need(isinstance(source_guard, dict) and source_guard, 'Missing frozen source guard')
    root = Path(root).resolve(strict=True)
    # Verify both families before importing/instantiating any tokenizer.
    checked = {family: _verified_model_files(root, family, source_guard) for family in MODELS}
    from transformers import AutoTokenizer
    from importlib.metadata import version
    tokens, entries = {}, {}
    for family, (folder, hashes) in checked.items():
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        expected = MODELS[family]
        need(config.get('model_type') == expected['model_type']
             and config.get('architectures') == [expected['architecture']],
             'Unsupported pinned model class for ' + family)
        generation = json.loads((folder / 'generation_config.json').read_text(encoding='utf-8'))
        eos = generation['eos_token_id']
        eos = eos if isinstance(eos, list) else [eos]
        need(eos and all(type(x) is int and x >= 0 for x in eos)
             and len(set(eos)) == len(eos) and generation.get('pad_token_id') == 0,
             'Invalid pinned EOS/PAD configuration')
        if family == 'gemma31b':
            need(eos == [1, 106, 50], '31B EOS list differs from frozen inference runtime')
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                                 trust_remote_code=False)
        need(tokenizer.is_fast and tokenizer.bos_token_id == 2 and tokenizer.pad_token_id == 0,
             'Tokenizer properties differ from the R0.10 audit')
        need(tokenizer.get_chat_template() == (folder / 'chat_template.jinja').read_text(encoding='utf-8'),
             'Tokenizer template differs from guarded source')
        literals = {str(x): tokenizer.decode([x], **DECODE_KWARGS) for x in eos}
        need(all(isinstance(v, str) and v for v in literals.values()), 'EOS must decode to a nonempty marker')
        entries[family] = {**expected, 'path': str(folder), 'files_sha256': hashes,
                           'tokenizer_class': type(tokenizer).__name__,
                           'eos_token_ids': eos, 'eos_token_literals': literals}
        tokens[family] = tokenizer
    spec = {'version': VERSION, 'method': METHOD, 'root': str(root),
            'decode_kwargs': dict(DECODE_KWARGS),
            'raw_records_and_token_ids_unchanged': True,
            'no_json_repair_or_gold_access': True,
            'internal_tokens_and_text_preserved': True,
            'helper_sha256': sha_file(__file__), 'models': entries,
            'versions': {name: version(name) for name in ('transformers', 'tokenizers')}}
    # Catch changes occurring during tokenizer construction as well.
    for family, (_, hashes) in checked.items():
        need(_verified_model_files(root, family, source_guard)[1] == hashes,
             'Metadata changed while loading tokenizer')
    return spec, tokens


def build_boundary_spec(root, source_guard):
    """Freeze source-guarded CPU tokenizer identities and the decoding boundary."""
    spec, _ = _load_spec_and_tokenizers(root, source_guard)
    return spec


def load_boundary(spec, source_guard):
    """Verify a frozen spec and return a raw-row -> scoring/evidence callable."""
    need(isinstance(spec, dict) and spec.get('version') == VERSION, 'Unknown prediction boundary')
    actual, tokenizers = _load_spec_and_tokenizers(spec['root'], source_guard)
    need(stable(actual) == stable(spec), 'Prediction boundary identity or policy changed')
    return PredictionBoundary(tokenizers, {family: item['eos_token_ids']
                              for family, item in actual['models'].items()})


class PredictionBoundary:
    """Token-level extraction; injectable tokenizers support CPU regression tests."""

    def __init__(self, tokenizers, eos_by_family):
        self.tokenizers = tokenizers
        self.eos = {k: tuple(v) for k, v in eos_by_family.items()}

    def __call__(self, row):
        need(row.get('condition_id') in CONDITIONS, 'Unknown boundary condition')
        family = CONDITIONS[row['condition_id']]
        ids = row.get('generated_token_ids')
        raw = row.get('raw_prediction')
        need(isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids),
             'Invalid generated token IDs at prediction boundary')
        removed = marker = None
        if row.get('status') == 'generation_error':
            need(raw is None and ids == [] and row.get('eos_token_id') is None,
                 'Generation failure must retain null prediction/empty IDs/no EOS')
            scoring = None
        else:
            need(row.get('status') == 'generated' and isinstance(raw, str), 'Unknown raw-row status')
            tokenizer = self.tokenizers[family]
            need(tokenizer.decode(ids, **DECODE_KWARGS) == raw,
                 'Raw decoded text differs from saved generated token IDs')
            recorded = row.get('eos_token_id')
            actual = ids[-1] if ids and ids[-1] in self.eos[family] else None
            need(recorded is None or type(recorded) is int, 'Invalid recorded EOS type')
            need(recorded == actual, 'Recorded final EOS differs from pinned EOS/token IDs')
            if recorded is not None:
                removed = recorded
                marker = tokenizer.decode([recorded], **DECODE_KWARGS)
                scoring = tokenizer.decode(ids[:-1], **DECODE_KWARGS)
            else:
                scoring = raw
        return {'version': VERSION, 'scoring_text': scoring,
                'removed_eos_token_id': removed, 'removed_eos_token_text': marker,
                'raw_text_sha256': text_sha(raw), 'scoring_text_sha256': text_sha(scoring),
                'generated_token_ids_sha256': object_sha(ids),
                'raw_generated_token_count': len(ids),
                'scoring_token_count': len(ids) - int(removed is not None)}


def patch_analyzer_source(text):
    """Pure, anchor-checked patch. Caller verifies the original analyzer SHA first."""
    def replace(old, new):
        nonlocal text
        need(text.count(old) == 1, 'Analyzer boundary patch anchor differs: ' + old[:90])
        text = text.replace(old, new, 1)

    replace('_strict = None\n', '''_strict = None
_prediction_boundary = None


def _load_prediction_boundary_module(expected_sha=None):
    path = Path(__file__).resolve().with_name('prediction_boundary.py')
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         'Prediction boundary helper missing or linked')
    if expected_sha is not None:
        need(sha_file(path) == expected_sha, 'Prediction boundary helper changed after binding')
    spec = importlib.util.spec_from_file_location('_r1_prediction_boundary', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path
''')
    replace("        result = score_one(ref, row['raw_prediction'], strict, semantic_fields)\n", '''        boundary = (_prediction_boundary(row) if _prediction_boundary is not None
                    else {'scoring_text': row['raw_prediction'], 'self_test_only': True})
        result = score_one(ref, boundary['scoring_text'], strict, semantic_fields)
        result['prediction_boundary'] = boundary
''')
    replace('def analyze(args):\n    global _strict\n',
            'def analyze(args):\n    global _strict, _prediction_boundary\n')
    replace("    need(sha_file(__file__) == binding['analysis_source_sha256'], 'Analyzer source changed after binding')\n", '''    need(sha_file(__file__) == binding['analysis_source_sha256'], 'Analyzer source changed after binding')
    boundary_module, boundary_path = _load_prediction_boundary_module(binding['prediction_boundary_helper_sha256'])
    need(sha_file(boundary_path) == binding['prediction_boundary_helper_sha256'],
         'Prediction boundary helper changed after binding')
    source_guard_path = Path(binding['source_guard_path'])
    need(sha_file(source_guard_path) == binding['source_guard_file_sha256'],
         'Frozen source guard bytes changed')
    source_guard = read_json(source_guard_path)
    need(digest(source_guard) == binding['source_guard_object_sha256'],
         'Frozen source guard object changed')
    need(digest(binding['prediction_boundary']) == binding['prediction_boundary_spec_sha256'],
         'Prediction boundary spec hash differs')
    need(Path(binding['prediction_boundary']['root']).resolve() == Path(binding['plan_path']).resolve().parent.parent,
         'Prediction boundary model root differs from frozen plan location')
    _prediction_boundary = boundary_module.load_boundary(binding['prediction_boundary'], source_guard)
''')
    replace("                        'strict': score['strict'], 'semantic': score['semantic']}) + '\\n')\n", "                        'prediction_boundary': score['prediction_boundary'],\n                        'strict': score['strict'], 'semantic': score['semantic']}) + '\\n')\n")
    replace("        'primary': primary, 'conditions': results, 'three_sft_checkpoint_descriptives': descriptive_seed,\n", "        'primary': primary, 'conditions': results, 'three_sft_checkpoint_descriptives': descriptive_seed,\n        'prediction_boundary': binding['prediction_boundary'],\n        'prediction_boundary_spec_sha256': binding['prediction_boundary_spec_sha256'],\n")
    replace("        'Malformed and generation-error rows remain in fixed denominators; missing technical rows block analysis.',\n", "        'Malformed and generation-error rows remain in fixed denominators; missing technical rows block analysis.',\n        'Scoring boundary: verify complete raw decode; omit only one recorded terminal EOS token; all other text/tokens retained.',\n")
    replace("    groups = refs['n1_groups']\n", "    groups = refs['n1_groups']\n    boundary_module, boundary_path = _load_prediction_boundary_module()\n    boundary_spec = boundary_module.build_boundary_spec(plan_path.resolve().parent.parent, source_guard)\n")
    replace("        'analysis_source_sha256': sha_file(__file__),\n", "        'analysis_source_sha256': sha_file(__file__),\n        'prediction_boundary': boundary_spec,\n        'prediction_boundary_spec_sha256': digest(boundary_spec),\n        'prediction_boundary_helper_sha256': sha_file(boundary_path),\n")
    compile(text, 'A5_R1_analyze_formal.py', 'exec')
    return text
