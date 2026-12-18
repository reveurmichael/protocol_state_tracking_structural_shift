# S14: generation budgets and hosted API evaluations

This directory supports Section S14 and Tables S44–S46 of the final revised manuscript, *High Accuracy in Validity Judgments Can Mask Protocol Execution Errors in Fine-Tuned Language Models* (v17).

The executable entry point replays references from the presented protocol rules, re-scores saved final answers with the frozen strict and compatibility scorers, and reproduces the Gemma paired protocol-bootstrap interval. It makes no network requests and does not load model weights.

## Run the CPU verification

From the repository root, with Python 3.10 or later and NumPy installed:

```sh
python -m pip install numpy
python code/revision/s14_budget_api/verify.py
```

The command writes `.audit/s14/report.json` and fails if hashes, reference replay, sample membership, archived score flags, or the reported results differ. A different report location can be selected with `--output`. The data root is derived from the script location, so the command does not depend on the author's machine paths.

| Paper location | Saved inputs and outputs | Verified results |
| --- | --- | --- |
| S14.1, Table S44 | [`gemma_budget/`](../../../data/revision/s14_budget_api/gemma_budget/) | ON-1024: 217/384 strict matches; ON-2048: 355/384; separate fence diagnostic: 381/384. By length, strict counts are 174/192 and 43/192 at 1024, then 191/192 and 164/192 at 2048. |
| S14.1, paired comparison | Same 384 inputs, 48 protocols | 138 repairs, zero regressions, 384 matching generation prefixes; +35.9375 percentage points, 95% interval [32.8125, 39.0625] from 50,000 stratified protocol-bootstrap draws, seed 2026120801. |
| S14.2, Table S45 | [`bailian48/`](../../../data/revision/s14_budget_api/bailian48/) | DeepSeek-v3.2: 3/48 strict matches and 10/48 after the separate fence diagnostic; GLM-5.4 and MiniMax-M4: 48/48 each. All 48 requests remain in each model's denominator, including one failed DeepSeek request. |
| S14.3, Table S46 | [`official96/`](../../../data/revision/s14_budget_api/official96/) | Official DeepSeek Flash: 96/96. The matching Gemma ON-2048 subset: 88/96 strict, 96/96 fence diagnostic. Ten trace identifiers overlap with the separate Bailian48 cohort. |

The report also recomputes semantic validity/record/joint scores, JSON/schema counts and Gemma mean generated-token/latency measurements. Mean Gemma generation is 919.48 to 1071.43 tokens; mean latency is 98.43 to 115.69 seconds per input. These are measurements of the recorded execution batches, not hardware-normalized efficiency claims.

## Scoring and native answer boundaries

`scoring.py` contains exact function-source extracts from the archived strict scorer and compatibility scorer. Strict scoring does not repair JSON, unwrap fences, sort records or drop failed rows. Its original regression cases are executed by the verifier. The separate diagnostic unwraps at most one complete outer plain-text or lowercase `json` code fence, rejecting multiple blocks, prose outside a block and incomplete fences.

Gemma output records include the original decoded continuation and generated token IDs, plus the archived native final span. Default verification checks the token boundary, final token suffix, raw-text suffix and archived scoring flags. It never searches the emitted thought text for an answer. Complete independent token re-decoding is optional because model tokenizer files are not redistributed here:

```sh
python -m pip install tokenizers==0.22.1
python code/revision/s14_budget_api/verify.py --tokenizer-json /path/to/tokenizer.json --output .audit/s14/tokenizer_report.json
```

Use the exact archived `tokenizer.json` for `google/gemma-4-31B-it` revision `842da3794eaa0b77d5f08bae87a17459d91ff475`. The command checks its SHA-256 against [`provenance.json`](../../../data/revision/s14_budget_api/provenance.json) before reading it. `native_parser.py` retains the original token-span parser. This optional check was run against the local archived tokenizer for all 768 Gemma continuations; no weights or generation were used.

## Recorded configurations and scope

- Gemma uses the same base checkpoint, prompt, NF4 quantization/BF16 computation, greedy decoding and 384 inputs in both budget conditions. The total generation cap includes thought, final and control tokens. The 2048 condition is a post-hoc sensitivity analysis; an OFF-at-2048 condition was not run. The RTX 5090 allocation is recorded at experiment-phase level; per-run hardware receipts and supplemental software versions were not preserved.
- The 48-input experiment accessed Alibaba Cloud Bailian with request identifiers `siliconflow/deepseek-v3.2`, `ZHIPU/GLM-5.4` and `MiniMax/MiniMax-M4`, native defaults and a 4096-token output cap. The 1600-token input allowance was a client cost reservation, not a common tokenizer or truncation rule. Model identifiers are service labels, not immutable checkpoint identifiers or an independent attestation of upstream infrastructure.
- The 96-input experiment used the official DeepSeek Flash endpoint, the recorded `deepseek-flash` identifier, HIGH reasoning and a 4096-token cap. It combines an initial 24-input pilot with 72 additional inputs. The Gemma comparison reuses exactly the same inputs from the 384-input budget experiment.
- These API cohorts differ in sample selection, provider and reasoning settings. They remain separate and do not support pooled totals or an equal-compute cross-provider ranking.

Each dataset has a `config.json` containing the scientific settings selected from its archived plan or binding. This release supports numerical verification of saved outputs. It does not claim to reproduce the complete historical GPU environment or re-run hosted services; the provider state, weights, tokenizer, adapters where relevant, and generation dependencies are separate requirements. No new API calls or GPU experiments were performed for this repository update.

## Data provenance

[`provenance.json`](../../../data/revision/s14_budget_api/provenance.json) records SHA-256 values for the source archives, every source member read and each published scientific file. Source archive checksums were checked against the accompanying checksum files. Only explicit scientific members were selected; account records, billing balances, credentials, tenant-specific endpoints, control-session files and private machine paths were omitted. API final answer contents and Gemma raw continuations/token IDs were preserved. Official API reasoning text and response identifiers were omitted because they are not used by the reported scoring.

The released files are curated projections, not byte-identical copies of the full execution archives. Their transformation descriptions and new hashes are recorded; the original archives' hashes are retained for provenance. Archived score flags are regression targets only: the verifier calculates new scores from answer text and replayed references.
