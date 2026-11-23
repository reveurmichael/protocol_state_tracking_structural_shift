# Protocol State Tracking Dataset v1

This dataset contains executable finite-state protocols and paired valid/invalid traces.

## Splits

| Split | Samples | Purpose |
|---|---:|---|
| train | 1626 | Training |
| dev | 360 | Model selection |
| test_id | 360 | In-distribution evaluation |
| test_family_ood | 1200 | Held-out retry-loop family |
| test_length_ood | 220 | Longer traces |

## Supervision conditions

- final_answer: validity only
- full_snapshot: validity and full state sequence
- compact_delta: ordered state changes
- shuffled_delta: deterministic order ablation

The input is identical across all four conditions. Only the assistant target changes.
Valid and invalid traces are balanced 1:1. Protocol overlap and broken-pair counts are zero.

Use `chat/<condition>/<split>.jsonl` for Qwen chat SFT. Disable Qwen3 thinking mode and
evaluate generated text with the project's strict JSON parser and pair-aware metrics.
