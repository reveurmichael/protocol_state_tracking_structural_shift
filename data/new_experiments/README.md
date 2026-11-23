# Supplementary experiment data

The files below give the numerical results for the original-task paired analysis, the structural extension, and the audit of repeated in-distribution tasks. Archive identifiers `seed42` through `seed46` correspond to Qwen runs 1 through 5.

## Files and units

- `s1_reported_disagreements.csv`: the two reported directions of record–judgment disagreement from the S1 server summary. Denominators are all inputs per checkpoint, not false-rejection counts. This file does not substitute for a raw-output audit or a complete 3×3 correctness cross-table. The Length rows are nested within Family.
- `n2_metrics.csv`: all five checkpoint estimates, length slices, fixed-run means, sample standard deviations, numerators, denominators, and descriptive protocol intervals. `n2_summary.json` also retains joint error counts, quality indicators, and analysis definitions. Figure 14 reads this CSV directly.
- `n1_primary.csv` and `n1_primary.json`: the four prespecified contrasts in complete-output accuracy, with Bonferroni-adjusted 98.75% protocol bootstrap intervals. Effects are target-off minus the stated comparator, in percentage points. `n1_complete_metrics.json` contains all conditions, paired transitions, and secondary descriptive comparisons. Protocol-level sufficient-statistic arrays are omitted from these compact summaries.
- `s2_metric_gap.csv` and `s2_direct_comparisons.json`: paired reanalysis of the existing E3 outputs. The archived CSV column `G_deltaR_minus_deltaV_pp` stores the change in state-record accuracy minus the change in validity accuracy. Both changes use target off minus clean. Effects and intervals are in percentage points. The direct difference between fixed checkpoints is included in the JSON.
- `n3_weighted_metrics.csv`: row-weighted, task-weighted, class-balanced task-weighted, and overlap-filtered estimates. Fractional weight masses are retained exactly; they are not new sample counts. `n3_pair_metrics.csv` reports complete-pair results. `n3_coverage.json` gives the input and class composition of each selected subset. Blank estimates denote a metric with no applicable denominator.
- `source_manifest.json`: source identifiers, SHA-256 digests, byte lengths, and checkpoint mapping for the files from which these summaries were extracted. The paths identify the original working archive and are not required to redraw the figure.

## Interpretation and reuse

N1 and N2 use the same 768 inputs from 96 protocol groups. N2 adds clean outputs for runs 1, 2, and 4 (2,304 outputs), and reuses the clean outputs for runs 3 and 5 from N1 (1,536 outputs). Thus, N2 is a five-checkpoint behavioral evaluation, not a five-checkpoint intervention replication. Neither 3,840 evaluation records nor five checkpoints constitute independent test datasets.

N2 intervals resample protocols within three fixed allocation strata, using the same resamples across checkpoints and lengths. They describe protocol variation conditional on the five fixed checkpoints. They do not replace the four adjusted N1 primary intervals. Length conditions differ in trace content as well as event count.

N3 is a reanalysis of historical ID outputs. Its task key includes the named rules, initial state, and complete event sequence; it does not collapse globally renamed structures. The original 360 rows contain 127 named tasks. Filtering train and development task-key overlaps leaves 27 invalid inputs, with no valid inputs or complete pairs. These estimates do not define a balanced, independent generalization test. Task reweighting does not remove training overlap.

Full output records for the N1 and N2 experiments are in [the frozen archives](../raw/). The [paired analysis files](../s2_metric_gap/) include S2 differences by input and protocol.

## Recreate the figure

From the repository root, run

```sh
python code/make_structural_extension_figure.py
```

The script requires Python 3, NumPy, and Matplotlib and writes PDF and PNG files in `figures/`. Colors and symbols identify metrics; they do not encode statistical significance.
