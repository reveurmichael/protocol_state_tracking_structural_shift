# What Accuracy Hides: Auditing Fine-Tuned Language Models for Protocol State Tracking

Given a set of transition rules and a sequence of events, can a language model tell whether the sequence is legal and correctly record the state changes along the way? This repository contains the synthetic protocols, replay-based scoring code, experiment results, and plotting data used to study that question. The [supplementary appendix](appendix.pdf) gives the scoring definitions, condition tables, uncertainty estimates, and worked examples.

| Question | Data | Code |
| --- | --- | --- |
| How does performance change across protocol families and longer traces? | [Benchmark inputs and reference outputs](data/benchmark/), [five-run scores and prompt comparisons](data/plot_data.json) | [Generator, replayer, and evaluators](code/benchmark/) |
| What changes when the current state is supplied explicitly? | [Pilot results by condition](data/e1_pilot_summary.csv) | [Pilot scoring and analysis](code/e1_followup/) |
| How does disabling a selected projection update affect rule discrimination on new protocols? | [Condition scores](data/e2_conditions.csv), [paired effects](data/e2_effects.json) | [Frozen design and verification](code/e2_confirmation/) |
| Does the same update affect decisions and state records on the original task? | [Original-task effects](data/e3_effects.json), [paired record–validity comparisons](data/s2_metric_gap/), [joint error counts](data/new_experiments/s1_reported_disagreements.csv) | [Backtest](code/e3_backtest/), [paired reanalysis](code/supplementary_analysis/) |
| How do five checkpoints perform on the 96 protocol groups in the structural extension, and does the intervention transfer? | [Five-checkpoint scores](data/new_experiments/n2_metrics.csv), [prespecified intervention contrasts](data/new_experiments/n1_primary.csv) | [Two-checkpoint intervention](code/n1_structural_extension/), [five-checkpoint evaluation](code/n2_n3/) |
| How much does the original in-distribution score depend on repeated tasks? | [Task overlap](data/new_experiments/n3_coverage.json), [reweighted scores](data/new_experiments/n3_weighted_metrics.csv) | [Overlap and weighting analysis](code/n2_n3/A5_N3_analyze_id_sensitivity.py) |

The longer original traces form a subset of the 1,200 traces from held-out protocol families. The structural extension uses a separate set of 768 inputs shared across five checkpoints. Only two of these checkpoints underwent the projection intervention on that set. The per-run identifiers `seed42` through `seed46` correspond to Qwen runs 1 through 5. The paired analysis compares the change in state-record accuracy with the change in validity accuracy on the same inputs. The archived CSV column `G_deltaR_minus_deltaV_pp` denotes this difference in percentage points.

## Verify the data

Run the following from the repository root. The benchmark check needs only Python and verifies the original file hashes, split sizes, and membership of the longer-trace subset.

```sh
python code/benchmark/verify_dataset.py
```

The four [experiment archives and checksums](data/raw/) contain saved outputs and configurations. The E2 and E3 verifiers use Python and NumPy to rescore those outputs and reproduce the reported intervals. The commands write reports under `.audit/`.

```sh
python -m pip install -r code/requirements.txt
python code/e2_confirmation/verify.py data/raw/a5_e2_paper_materials.zip --output-dir .audit/e2
python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir .audit/e3
```

The state-information pilot and early prompt comparisons are distributed as reported aggregates. Individual-output verification uses the records identified in the corresponding experiment archive. Running models requires the base weights, adapters, and GPU dependencies described in the experiment configurations.

## Reproduce the figures

The following commands read the published CSV and JSON files and write the plots to `figures/`. See the [plotting guide](code/figures/README.md) for the remaining generators and their inputs.

```sh
python code/make_e2_confirmation.py
python code/make_structural_extension_figure.py
```
