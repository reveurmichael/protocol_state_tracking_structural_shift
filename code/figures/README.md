# Figure data and generators

Run these commands from the repository root after installing the [plotting requirements](../requirements.txt). Each script reads the listed inputs and exports a vector PDF and a PNG to `figures/`.

| Plot | Command | Inputs |
| --- | --- | --- |
| Projection intervention on new protocols | `python code/make_e2_confirmation.py` | [All conditions](../../data/e2_conditions.csv), [paired effects and intervals](../../data/e2_effects.json) |
| Five-checkpoint structural extension | `python code/make_structural_extension_figure.py` | [Unrounded metric estimates](../../data/new_experiments/n2_metrics.csv) |
| Original-task projection backtest | `python code/figures/make_e3_backtest.py` | [Backtest effects](../../data/e3_effects.json) |
| State-information pilot | `python code/figures/make_e1_followup.py` | [Pilot scores](../../data/e1_pilot_summary.csv) |
| Benchmark performance, prompts and error profiles | `python code/figures/make_figures_publication.py` | [Benchmark and prompt summaries](../../data/plot_data.json) |

The benchmark script also invokes the [audit diagram generator](make_audit_diagrams.py), which draws the recorded example and the experimental design from definitions in the script. Historical generators reproduce the underlying benchmark measurements. Labels and typography can vary between exports.
