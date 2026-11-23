# State-information pilot

This directory preserves available E1 input builders, the strict scorer, semantic scorer, runner, and analysis sources. The original Python files are copied without modification. Historical server paths and command defaults record the execution environment; they are not portable model locations.

The pilot evaluates 24 source groups and 96 inputs per checkpoint and condition. Complete records and validity judgments are scored separately. The principal paper results are reported aggregates in `data/e1_pilot_summary.csv`; the figure generator is `code/figures/make_e1_followup.py`.

The runtime helper and `A5_E1_analyze_pilot.py` are included beside the scripts that import them. The paired comparison helper `A5_E1_compare_lookup.py` is also supplied. The full pilot output collection is not supplied. The material therefore supports aggregate inspection, scoring-definition review, and figure reproduction, rather than a claim that the complete original GPU workflow can be rerun from this directory alone.

Model checkpoints, their adapters, the original pilot inputs, and the original GPU environment are required for model execution.
