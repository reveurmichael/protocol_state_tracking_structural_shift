# Data for S12

See the [verification and scope notes](../../../code/revision/s12_model_prompt/README.md)
and run `python code/revision/s12_model_prompt/verify.py` from the repository root.

* `gemma/` and `qwen4/`: original and explicit-output prompt conditions, each with
  the unadapted base and fixed SFT seeds 101–103. Every `*.raw.jsonl.gz` contains
  768 original outcome rows; the paired `*.scored.jsonl.gz` preserves archived
  row-level analysis and answer-boundary evidence. Scores are recomputed rather
  than accepted from these analysis files.
* `inputs/`: gold-free prompts, reference answers, and the explicit instruction.
  References are verified by replay and never appended to generation prompts.
* `settings.json`: scientific model/training/decoding settings and availability
  limits, selected from the recorded plans and bindings.
* `provenance.json`: source archive/member identities, original and published
  hashes, and all transformations.
* `reported_tables.json`: a compact result of the CPU verification, including
  Tables S40–S41 and the Gemma4 joint-error counts.

The two prompts reuse the same 768 tasks, and the three SFT seeds reuse those
inputs. They are not independent confirmation sets. The archive selection excludes
Gemma12B and the older ID/family evaluations because they are outside the S12
comparison. Original archives are identified by hash; only the explicitly listed
scientific members are distributed here.
