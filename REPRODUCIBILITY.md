# Reproducing the v17 companion materials

This release accompanies *High Accuracy in Validity Judgments Can Mask Protocol Execution Errors in Fine-Tuned Language Models*, final first-round revision v17 (18 December 2026). It preserves the earlier benchmark and intervention evidence and adds the experiments reported in Supplementary Sections S12–S15. No new model training, inference, or API requests were performed to prepare this release.

## Paper-to-material correspondence

| Appendix | Evidence and implementation | Verification scope |
| --- | --- | --- |
| S1–S3: task, benchmark, settings | [Dataset](data/benchmark/), [benchmark implementation](code/benchmark/), [reported summaries](data/plot_data.json) | Dataset hashes, split counts, and membership; historical prompt results retain their original availability limits. |
| S4: state-information pilot | [Condition aggregates](data/e1_pilot_summary.csv), [pilot scripts](code/e1_followup/) | Reported aggregates; individual outputs are not supplied for every historical pilot condition. |
| S5: projection confirmation | [E2 archive](data/raw/a5_e2_paper_materials.zip), [verification](code/e2_confirmation/verify.py) | Rescore 18,432 saved predictions in 24 conditions; reproduce four primary adjusted bootstrap intervals. |
| S6–S7: original-task backtest and scoring | [E3 archive](data/raw/a5_e3_results.tar.gz), [verification](code/e3_backtest/verify.py) | Rescore 6,240 saved predictions and reproduce 66 intervals; the Length set is nested within Family OOD. |
| S8–S9: joint errors and paired metric gaps | [Joint counts](data/new_experiments/s1_reported_disagreements.csv), [metric-gap analysis](data/s2_metric_gap/), [portable guide](code/supplementary_analysis/README.md) | S1 checks two archived checkpoints across three splits; S2 rescores 6,240 outputs and reproduces the paired metric-gap results and intervals. |
| S10: eight-state extension | [Results](data/new_experiments/), [N1 intervention archive](data/raw/n1_results.tar.gz), [N2/N3 archive](data/raw/n2_n3_results.tar.gz), [N1 code](code/n1_structural_extension/), [N2/N3 code](code/n2_n3/) | Five-checkpoint clean evaluation and two-checkpoint intervention have distinct scopes. Historical generation controllers retain their recorded source bindings. |
| S11: ID overlap and weighting | [Coverage](data/new_experiments/n3_coverage.json), [weighted metrics](data/new_experiments/n3_weighted_metrics.csv), [analysis](code/n2_n3/A5_N3_analyze_id_sensitivity.py) | Task-key overlap and descriptive reweighting of recorded outputs. |
| S12, Tables S40–S41 | [Model/prompt guide](code/revision/s12_model_prompt/), [data](data/revision/s12_model_prompt/) | Gemma4/Qwen4 Base and three fixed SFT checkpoints, original/explicit-output prompts, 768 shared inputs. |
| S13, Tables S42–S43 | [Reasoning guide](code/revision/s13_reasoning/), [data](data/revision/s13_reasoning/) | Qwen4 OFF/HIGH on 192 shared inputs, fixed-checkpoint paired estimates and recorded generation costs. |
| S14, Tables S44–S46 | [Budget/API guide](code/revision/s14_budget_api/), [data](data/revision/s14_budget_api/) | Gemma4 cap sensitivity and separately reported 48-input and 96-input hosted-service cohorts. |
| S15, Tables S47–S49 | [Feedback guide](code/revision/s15_feedback/), [data](data/revision/s15_feedback/) | One revision round, shared 192 initial answers, repairs/regressions and paired protocol uncertainty. |

## CPU verification

Use Python 3.12 or later. From the repository root:

```sh
python -m pip install -r code/requirements.txt
python code/verify_release.py
python code/benchmark/verify_dataset.py
python code/e2_confirmation/verify.py data/raw/a5_e2_paper_materials.zip --output-dir .audit/e2
python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir .audit/e3
python code/verify_legacy_analysis.py --full
python code/revision/s12_model_prompt/verify.py
python code/revision/s13_reasoning/verify.py
python code/revision/s14_budget_api/verify.py
python code/revision/s15_feedback/verify.py
```

The experiment guides give the S12–S15 verification commands, file layouts, and provenance. Verification uses saved responses; it does not call hosted services or load model weights. The [release manifest](release_manifest.json) covers published scientific files under `code/`, `data/`, and `supplement/`, plus `appendix.pdf`. Curated selections and any transformations are recorded in each package's provenance. A hash match establishes file integrity, not the validity of a scientific conclusion. [validation.json](validation.json) records the checks actually run for this release.

The legacy command uses the E3 extraction from the preceding command and assembles byte-identical frozen helpers under `.audit/legacy/`. It checks S1's two archived checkpoints, distinguishes its synthetic pipeline fixtures, and fully recomputes the S2 metric-gap analysis. N3 validation here covers constructed weighting/scoring tests, not a new numerical replay of the complete five-checkpoint inventory.

## Interpretation and availability limits

- Formal StrictEM, semantic field scores, typed-schema compliance, and bounded outer-fence diagnostics are separate quantities. Do not normalize outputs to improve the formal scores. Denominators include the failed request in the 48-input API pilot.
- Qwen3/Llama used an RTX 4090 (24 GB); larger Gemma4/Qwen4 configurations used an RTX 5090 (32 GB). There was no matched cross-GPU evaluation. The latter allocation is recorded at the experiment-phase level; per-run hardware receipts and supplemental software-version records were not retained.
- The Qwen4 GGUF source is `unsloth/Qwen4-35B-A3B-GGUF`, commit `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, UD-IQ4_XS. Its exact BF16 parent revision was not established. Model-specific configurations and quantization differ across families.
- Native reasoning and generation-cap comparisons change realized computation. Latency and token counts describe the recorded batches, not equal-resource rankings. The two hosted-service cohorts differ in provider/service identifier, samples, and reasoning settings; ten trace identifiers overlap, so they must not be pooled as independent evaluations.
- The feedback experiment uses one fixed quantized base and one revision round. Rule feedback supplies an error category and, when applicable, the first mismatching record index; it does not supply correct state values or a complete reference answer. It is not a multi-agent or iterative-convergence experiment.
- Aggregate-only historical results remain labelled as such. Saved model outputs permit rescoring only where those outputs are included. Full model reruns additionally require the specified weights/adapters, tokenizer, runtime dependencies, and hardware or service access. Those artifacts and credentials are not bundled. Historical configuration paths inside retained archives are provenance, not portable execution instructions; use each published guide for runnable commands.

## Figures and appendix

The [figure guide](code/figures/README.md) lists aggregate-to-figure commands. Recreating these figures does not regenerate model predictions. Historical figure filenames and styling are retained; map them by the described experiment rather than assuming filenames are current manuscript figure numbers.

The root [appendix PDF](appendix.pdf) is byte-identical to the approved v17 submission attachment. Its SHA-256 is `ac43a5242ad05b0eaad799a9a7336a81d5b54f217f00a1046abb83529bef2bc9`. To compile the supplied source with XeLaTeX, first create `.build/appendix`, then run twice:

```sh
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build/appendix supplement/appendix.tex
```

Recompilation can change PDF metadata or pagination with a different TeX environment. The supplied root PDF remains the approved publication artifact. Reviewer correspondence, marked-up manuscripts, and internal revision notes are maintained separately from this public experiment repository.
