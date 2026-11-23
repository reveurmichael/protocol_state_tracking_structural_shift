# Benchmark inputs and reference outputs

`protocol_state_tracking_v1/` is the original released benchmark, copied without altering any dataset, reference, configuration, or original manifest bytes. It includes 300 protocol definitions, chat inputs and reference supervision in four output representations, and the original integrity manifest.

| Split | Input rows | Role |
|---|---:|---|
| Training | 1,626 | Fine-tuning data |
| Development | 360 | Configuration checks |
| Test-ID | 360 | Performance within the training distribution |
| Family OOD | 1,200 | Original structural-shift evaluation |
| Length | 220 | A subset of Family OOD |

The main complete-output benchmark uses `chat/compact_delta/`. `supervision/` retains the corresponding structured references. The other representations are preserved as part of the original release, without implying that all were used for every reported analysis.

## Task overlap and interpretation

The original dataset README and manifest report no overlap in protocol identifiers. This historical identifier check does not establish distinct task content across splits. The later N3 content audit defines a named task by its rules, initial state, and complete event sequence, excluding protocol IDs and reference answers. It identifies 127 distinct named tasks among the 360 Test-ID rows: 323 rows share a task key with training and 333 with training or development. All Test-ID rule tables occur in training. The paper and appendix report weighting and overlap sensitivity using this later definition.

Excluding training-matched task keys leaves 37 rows (6 valid and 31 invalid). Excluding development matches as well leaves 27 invalid rows and no complete valid--invalid pairs. These slices do not replace a balanced, independent generalization test. The original manifest is retained as a historical integrity record; this explanation supplies the scope of its overlap field.

The separate N1/N2 structural-extension inputs and their frozen references are stored in the corresponding original archives under `../raw/`. N2 shares N1's 768 inputs and reuses its two clean-checkpoint outputs. The full historical metadata and scored outputs remain in those archives.

Run `python code/benchmark/verify_dataset.py` from the repository root for file hashes, row counts, and nested-membership checks. This integrity check does not rerun a model or replace the N3 content-overlap analysis.
