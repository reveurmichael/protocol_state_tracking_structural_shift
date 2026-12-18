# High Accuracy in Validity Judgments Can Mask Protocol Execution Errors in Fine-Tuned Language Models

Companion materials for the final first-round revised manuscript (v17, 18 December 2026).

Given transition rules and an event sequence, can a language model judge validity and correctly record the state changes? This repository provides the synthetic protocols, replay-based scoring code, saved model outputs, reported aggregates, and plotting data used to study this question. High validity accuracy can coexist with errors in the accompanying execution records; scores depend on the task, prompt, model configuration, and inference setting.

The [supplementary appendix](appendix.pdf) is the same PDF supplied with v17 (Sections S1–S15, Tables S1–S49). Its [LaTeX source](supplement/appendix.tex) is included. The [reproduction guide](REPRODUCIBILITY.md) maps the paper to the available evidence, commands, and limitations.

| Question | Data | Code |
| --- | --- | --- |
| How does performance change across protocol families and longer traces? | [Benchmark inputs and reference outputs](data/benchmark/), [five-run scores and prompt comparisons](data/plot_data.json) | [Generator, replayer, and evaluators](code/benchmark/) |
| What changes when the current state is supplied explicitly? | [Pilot results by condition](data/e1_pilot_summary.csv) | [Pilot scoring and analysis](code/e1_followup/) |
| How does disabling a selected projection update affect rule discrimination on new protocols? | [Condition scores](data/e2_conditions.csv), [paired effects](data/e2_effects.json) | [Frozen design and verification](code/e2_confirmation/) |
| Does the same update affect decisions and state records on the original task? | [Original-task effects](data/e3_effects.json), [paired record–validity comparisons](data/s2_metric_gap/), [joint error counts](data/new_experiments/s1_reported_disagreements.csv) | [Backtest](code/e3_backtest/), [paired reanalysis](code/supplementary_analysis/) |
| How do five checkpoints perform on the 96 protocol groups in the structural extension, and does the intervention transfer? | [Five-checkpoint scores](data/new_experiments/n2_metrics.csv), [prespecified intervention contrasts](data/new_experiments/n1_primary.csv) | [Two-checkpoint intervention](code/n1_structural_extension/), [five-checkpoint evaluation](code/n2_n3/) |
| How much does the original in-distribution score depend on repeated tasks? | [Task overlap](data/new_experiments/n3_coverage.json), [reweighted scores](data/new_experiments/n3_weighted_metrics.csv) | [Overlap and weighting analysis](code/n2_n3/A5_N3_analyze_id_sensitivity.py) |
| How do Gemma4 and Qwen4 respond to fine-tuning and explicit output instructions? (S12) | [Fixed inputs, outputs, and results](data/revision/s12_model_prompt/) | [Model and prompt comparisons](code/revision/s12_model_prompt/) |
| How does Qwen4 native reasoning OFF/HIGH change accuracy and recorded generation costs? (S13) | [192-input comparison](data/revision/s13_reasoning/) | [Reasoning comparison](code/revision/s13_reasoning/) |
| How do generation caps and hosted-service settings relate to performance? (S14) | [Budget comparison and separate API cohorts](data/revision/s14_budget_api/) | [Budget and API analyses](code/revision/s14_budget_api/) |
| What changes after one self-review or rule-feedback round? (S15) | [Shared initial answers and revisions](data/revision/s15_feedback/) | [Paired feedback analysis](code/revision/s15_feedback/) |

The longer original traces form a subset of the 1,200 traces from held-out protocol families. The structural extension uses a separate set of 768 inputs shared across the five Qwen3 checkpoints; only two underwent the projection intervention. The per-run identifiers `seed42` through `seed46` correspond to Qwen3 runs 1 through 5. Gemma4 and Qwen4 reuse these 768 extension inputs, with three fixed fine-tuning seeds (101–103) per family. Later subsets reuse studied protocols and do not constitute independent confirmation. The archived CSV column `G_deltaR_minus_deltaV_pp` denotes the paired change in record accuracy minus the change in validity accuracy, in percentage points.

## Recorded model configurations

Qwen3 and Llama experiments used an NVIDIA GeForce RTX 4090 (24 GB). The larger Gemma4 and Qwen4 configurations used an RTX 5090 (32 GB). Hardware, architecture, quantization, tokenization, and implementation were not standardized across families. The 5090 allocation is supported by phase-level records; individual run-specific hardware receipts and supplemental software-version records were not preserved. Timing describes the recorded execution batches, not a hardware-normalized efficiency ranking.

The Qwen4 experiments use a third-party Qwen4-35B-A3B UD-IQ4_XS GGUF; its exact BF16 parent revision was not established. Gemma4 uses the recorded Gemma-4-31B-it configuration. See S12 and the experiment guides for training and generation details. Equal token caps do not imply equal realized computation. The two hosted-service cohorts retain their separate samples, identifiers, settings, and denominators.

## Verify the data

Run the following from the repository root. The benchmark check needs only Python and verifies the original file hashes, split sizes, and membership of the longer-trace subset.

```sh
python code/benchmark/verify_dataset.py
```

The four [experiment archives and checksums](data/raw/) contain saved outputs and configurations. The E2 and E3 verifiers use Python and NumPy to rescore those outputs and reproduce the reported intervals. The commands write reports under `.audit/`.

```sh
python -m pip install -r code/requirements.txt
python code/verify_release.py
python code/e2_confirmation/verify.py data/raw/a5_e2_paper_materials.zip --output-dir .audit/e2
python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir .audit/e3
python code/verify_legacy_analysis.py --full
```

The S12–S15 guides linked above provide CPU commands for rescoring saved outputs and checking the added tables. Formal StrictEM is kept separate from bounded outer-code-fence diagnostics; failed API requests remain in the reported denominators. These commands make no paid API calls and perform no training or model inference.

```sh
python code/revision/s12_model_prompt/verify.py
python code/revision/s13_reasoning/verify.py
python code/revision/s14_budget_api/verify.py
python code/revision/s15_feedback/verify.py
```

The state-information pilot and early prompt comparisons retain their aggregate-only availability limits. Rescoring saved predictions is distinct from repeating model generation, which additionally requires model weights, adapters, tokenizers, GPU dependencies, or access to the recorded service. Model weights, adapters, and credentials are not bundled. See the [reproduction guide](REPRODUCIBILITY.md) for the precise scope and [validation record](validation.json) for checks performed on this release.

## Reproduce the figures

The following commands read the published CSV and JSON files and write the plots to `figures/`. See the [plotting guide](code/figures/README.md) for the remaining generators and their inputs.

```sh
python code/make_e2_confirmation.py
python code/make_structural_extension_figure.py
```
