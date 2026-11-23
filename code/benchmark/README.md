# Benchmark research code

This directory contains a selected snapshot of the local protocol-state-tracking research implementation: protocol schemas, generation and replay, output parsing and scoring, training and evaluation utilities, and core CPU tests. These copied files are preserved byte for byte. `source_manifest.json` records their hashes. The snapshot is not a claim that every file is the exact version executed in every historical experiment; the frozen E2, E3, N1, and N2/N3 archives provide their own execution provenance.

The primary released dataset is at `../../data/benchmark/protocol_state_tracking_v1/`. The three small JSON files under `data/examples/` are unit-test fixtures, not experimental datasets. The configs are research examples; dataset-specific generation parameters are retained in the released dataset's `generation_config.yaml`.

## CPU verification

From the repository root, this standard-library-only command checks all 44 entries of the original dataset manifest, the five split sizes in all four output representations, and the nested Length membership:

```sh
python code/benchmark/verify_dataset.py
```

To install the research package and run its core tests in an appropriate Python environment:

```sh
python -m pip install -e "code/benchmark[dev]"
python -m pytest code/benchmark/tests
```

`pyproject.toml` retains the local snapshot's declared versions. This is separate from the archived GPU runtime and does not pin a byte-identical historical execution environment. The structural data models, interpreter, and parsing tests require no GPU or model weights.

## Evaluation interfaces

The model evaluation scripts require external model weights, adapters, a compatible CUDA-enabled PyTorch stack, Transformers, PEFT, and quantization dependencies. The data and output directories are explicit command-line arguments. For the complete-output Qwen benchmark, select `--supervision compact_delta`, the `chat/compact_delta/` input directory, and the recorded token limits. The evaluator's generic default output limit is intended for validity-only output, so it should not be used as the complete-output setting.

For example, the interface for a configured model environment is:

```sh
python code/benchmark/scripts/evaluate_qwen3_qlora.py \
  --model-path /path/to/base-model \
  --adapter-path /path/to/adapter \
  --data-root data/benchmark/protocol_state_tracking_v1/chat/compact_delta \
  --output-dir /path/to/new-evaluation \
  --supervision compact_delta --max-length 1024 --max-new-tokens 256
```

This is a runnable interface template, not a replacement for the exact archived checkpoint and configuration. Training uses `train_qwen3_qlora.py` or `llama31_qlora.py`; no training is started by packaging or building this repository. Frozen intervention runners belong to the separate experiment-code directories and preserve their original dependencies.

The original generator and release-construction workflow also used intermediate development data. That workflow and its unrelated smoke-test datasets are not duplicated here. The completed release and its integrity manifest are supplied directly.
