# S15: single-round self-review and rule feedback

This package supports v17 Supplementary Section S15, Tables **S47–S49**
(`tab:supp-r5-main`, `tab:supp-r5-length`, `tab:supp-r5-cost`). Data are under
[`data/revision/s15_feedback`](../../../data/revision/s15_feedback).

From the repository root, with Python 3.10+ and NumPy:

```sh
python code/revision/s15_feedback/feedback.py
python code/revision/s15_feedback/verify.py --output .audit/revision/s15.json
```

The first command exercises the original feedback contract on constructed cases.
The verifier checks publication hashes, replays 192 reference executions from the
input messages, reconstructs all **384** frozen revision requests, verifies that both
arms use the same initial answer, and confirms that feedback contains only an error
category and optional first mismatching record index. It validates native OFF token
boundaries and raw/final text spans, rescores **192 reused initial outputs plus 384
revision outputs**, compares every per-input score, and recomputes every numeric
aggregate and 50,000-draw protocol-bootstrap interval in the archived analysis.
It uses the exact frozen strict/semantic scoring functions in the sibling
[`s13_reasoning`](../s13_reasoning) package and requires no model, network call, or GPU.

Expected strict counts are **78 → 82 / 88 out of 192** (direct → self-review / feedback).
Self-review repairs 4 of the same 114 initial errors; feedback repairs 10. Both
preserve all 78 initially correct answers. Feedback minus self-review is **3.125 pp**,
with descriptive 95% paired interval **[1.041667, 5.729167] pp**. The length-conditioned
counts and generation costs are also recomputed, including initial-plus-revision cost.

## Published records

- `requests.json.gz`: exact 384 interleaved requests, including task messages, shared
  initial answer, arm-specific revision instruction, and frozen prompt token IDs.
- `raw/direct.jsonl.gz`: exact earlier S13 base-OFF outputs reused as initial answers.
- `raw/revisions.jsonl.gz`: exact 384 additional recorded outputs, without filtering.
- `references.json`, `groups.json`: 192 inputs, 24 protocols, 96 pairs, three strata.
- `archived_scores/`, `archived_analysis.json`: original scored records and full
  summaries, checked against fresh CPU recomputation.
- `plan.json`, `binding.json`, `feedback_audit.json`: frozen design and execution
  configuration. Pending flags refer to the pre-run freeze, not the final completion
  state. `binding.json` has only the old machine-root prefix removed from source-file
  map keys; the original binding hash remains in the raw outputs and provenance.
- `provenance.json`, `SHA256SUMS.json`: source identity, documented transformations,
  and publication checksums. Compression is lossless; raw outputs were not rewritten.

`feedback.py` preserves the exact original bounded-feedback/message construction
functions. `paired_statistics.py` preserves the original analysis functions with a
portable helper import. `recorded_generation/` preserves exact excerpts of the
generation/capture methods. These excerpts document the actual implementation but
are **not standalone model launchers**: they require the original bound runtime.

## Interpretation and regeneration limits

This is one fixed unadapted Qwen4-35B-A3B UD-IQ4_XS base under native OFF, one
revision per arm, with greedy decoding, a 1,536-token revision-input cap, and a
1,024-token *additional* generation cap. It performs no training. Feedback supplies
external task information; this is a tool-assisted workflow, not demonstrated
improvement in intrinsic model reasoning or a multi-agent/iterative system.
The 192 already studied inputs were selected after the earlier HIGH comparison;
this is not independent confirmation or a population-level guarantee.

The GGUF source revision is `3260a77d6f04ad2a5b227b1915b6a1d148140fad` in
`unsloth/Qwen4-35B-A3B-GGUF`; the exact parent BF16 revision is unestablished.
The experiments are recorded at the RTX 5090 (32 GB) phase level, without individual
run-specific hardware receipts or supplemental software-version records. Timing
describes the recorded batch and excludes CPU replay/tokenization/setup. Similar
caps do not establish equal compute, and this experiment does not show superiority
to the earlier native-HIGH configuration on the same inputs.

The CPU audit does not reload the original tokenizer or regenerate predictions.
Full generation needs the matching GGUF, tokenizer and runtime implementation,
plus the GPU environment; these model artifacts are not distributed here.
