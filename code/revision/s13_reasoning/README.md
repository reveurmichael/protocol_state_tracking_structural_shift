# S13: native reasoning OFF/HIGH

This package supports v17 Supplementary Section S13, Tables **S42–S43**
(`tab:supp-qwen4-high`, `tab:supp-qwen4-cost`). The published data are under
[`data/revision/s13_reasoning`](../../../data/revision/s13_reasoning).

From the repository root, using Python 3.10+ and NumPy:

```sh
python code/revision/s13_reasoning/verify.py --output .audit/revision/s13.json
```

The verifier checks the publication hashes and original raw-output receipt hashes,
replays all 192 references from the stated rules and events, checks the saved native
token boundaries and text spans, and rescores all **1,536** recorded outputs. It compares
every strict/semantic per-input record with the archived analysis, recomputes all
numeric aggregates, and reproduces the **50,000-draw stratified paired protocol bootstrap**.
No model, weights, tokenizer, network connection, or GPU is loaded. `--data` can select
another copy of the published data directory. The default resolves relative to the
script, so the command does not depend on the author's workstation paths.

The table counts must be:

| Checkpoint | OFF | HIGH |
|---|---:|---:|
| Base | 78/192 | 191/192 |
| Seed 101 | 75/192 | 191/192 |
| Seed 102 | 75/192 | 189/192 |
| Seed 103 | 59/192 | 186/192 |

The equal-weight three-checkpoint HIGH-minus-OFF effect is **61.9792 pp**,
with descriptive 95% interval **[56.7708, 67.1875] pp**. Table S43 is computed
from the archived generated-token counts and elapsed generation times.

## Files and provenance

- `strict_scoring.py`, `semantic_scoring.py`, and `recorded_scoring.py` retain the
  exact frozen scoring/native-boundary function bodies, with portable imports/helpers.
- `paired_statistics.py` is the original three-checkpoint bootstrap module.
- `verification.py` adds publication integrity checks and replay from the supplied
  task text. This replay checks consistency with the labels; it is not an independent
  externally annotated benchmark.
- `recorded_generation/` contains exact capture/boundary function excerpts from
  the actual generation workers. These are **reference excerpts, not standalone GPU
  launch scripts**. They require the original bound GGUF runtime and module globals.
- `provenance.json` records the source SHA-256, publication transformations, and
  original archive identity for each selected artifact. Raw JSONL and archived per-row
  scores are losslessly gzipped. Runtime path prefixes in model receipts are removed;
  model basenames, sizes, hashes, output hashes, and results are retained.
- `inputs.json` retains the original OFF/HIGH prompt token IDs. `prompts.json`
  contains the original system/user messages reused by the later S15 requests;
  no reference answer is added to these task messages.
- The frozen plans describe the state *before* generation. Their pending/preflight
  fields are historical; the completion receipts and recorded outputs establish what
  subsequently ran. The original seed-101 pilot and the later seed-102/103 extension
  remain distinguishable.

## Recorded configuration and scope

The model is the fixed third-party `unsloth/Qwen4-35B-A3B-GGUF`, revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, in `UD-IQ4_XS` quantization.
The exact parent BF16 revision was not established. The base and fixed final SFT
checkpoints share 192 explicit-output inputs from 24 protocols (96 pairs). Both
modes use greedy decoding and a 2,048-token total generation cap, including
reasoning, final-answer, and control tokens. Bootstrap sampling uses whole protocols
within three strata; it does not treat 576 seed–input observations as independent.
The recorded mode name `on` means native **HIGH**, not an additional third setting.

The experiments are recorded at the RTX 5090 (32 GB) phase level. Individual run-specific
hardware receipts and supplemental software versions were not preserved. Qwen3/Llama
experiments elsewhere used an RTX 4090 (24 GB). These timing measurements describe
their own batches; they are not an equal-hardware or equal-compute efficiency ranking.
The seed extension is post hoc and uses already studied inputs, not independent
confirmation or population-level training-seed inference.

This CPU command does **not** rerun training/generation or re-encode token IDs with
the original tokenizer. The raw token arrays, model/adapter hashes, task messages,
native boundary rules, and capture excerpts are supplied for inspection. Full model
regeneration additionally requires the matching GGUF files, fixed adapters,
tokenizer/runtime implementation, and GPU environment; they are not bundled here.
Generated reasoning text is a recorded model output, not evidence that its hidden
reasoning process is correct.
