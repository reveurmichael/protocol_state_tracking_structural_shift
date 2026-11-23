"""Plot E2 confirmation aggregates without running inference or a new bootstrap.

Reads data/e2_conditions.csv and data/e2_effects.json from the repository root.
To refresh those files from the original archive, pass --archive PATH.
Only JSON data are read from the ZIP; archived scripts are never executed.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").is_dir())
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TEAL, BLUE, GOLD = "#187F72", "#557A9C", "#C99A42"
GRAY, GRID = "#606B67", "#E1E7E4"


def extract_source(archive):
    """Keep reported full precision; the CSV rates are percentages, D/B are scores."""
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as source:
        raw = source.read("sources/run/analysis.json")
        analysis = json.loads(raw)
        assert analysis["status"] == "COMPLETE_FROZEN_CONFIRMATION_ANALYSIS"
        assert len(analysis["protocol_order"]) == 192
        rows = []
        for model, arms in analysis["metrics"].items():
            for arm, conditions in arms.items():
                for condition, metrics in conditions.items():
                    strict = metrics["strict_native"]
                    semantic = metrics["semantic_native"]
                    diagnostic = metrics["diagnostic"]
                    counts = semantic["counts"]
                    assert strict["count"] == 768
                    assert diagnostic["quartets"] == 192
                    rows.append({
                        "checkpoint": model, "task": arm, "condition": condition,
                        "protocol_groups": diagnostic["quartets"],
                        "inputs": strict["count"], "valid_inputs": strict["gold_valid_count"],
                        "invalid_inputs": strict["gold_invalid_count"],
                        "D": diagnostic["D_mean"], "B": diagnostic["B_mean"],
                        "Q4_pct": 100 * diagnostic["four_cell_accuracy"],
                        "StrictEM_pct": 100 * strict["complete_output_accuracy_all"],
                        "SemV_pct": 100 * semantic["validity_accuracy_all"],
                        "SemR_pct": 100 * semantic["state_record_accuracy_all"],
                        "strict_complete_correct": strict["counts"]["complete_correct"],
                        "semantic_validity_correct": counts["validity_correct"],
                        "semantic_records_correct": counts["records_correct"],
                        "false_rejection_count": counts["false_rejection"],
                        "false_acceptance_count": counts["false_acceptance"],
                        "validity_unscored_count": counts["validity_unscored"],
                        "records_unusable_count": counts["records_unusable"],
                    })
        primary = []
        secondary = []
        for key, value in analysis["primary"].items():
            checkpoint, contrast = key.split("_", 1)
            primary.append({"checkpoint": checkpoint, "contrast": contrast,
                            "mean": value["mean"],
                            "ci": value["family_adjusted_interval_98_75"],
                            "confidence_level": 0.9875,
                            "units": "natural_log_probability_difference",
                            "direction": "clean_minus_target_off" if contrast == "dependence" else "target_effect_minus_mean_control_effect"})
        for checkpoint, arms in analysis["secondary"].items():
            for arm, result in arms.items():
                for key, value in result["paired_differences"].items():
                    condition, metric = key.split("/", 1)
                    if condition == "target_off" and metric in ("strict_EM", "SemV", "SemR"):
                        secondary.append({"checkpoint": checkpoint, "task": arm,
                                          "condition": condition, "metric": "StrictEM" if metric == "strict_EM" else metric,
                                          "mean": value["mean"], "ci": value["interval_95"],
                                          "confidence_level": 0.95, "units": value["units"],
                                          "direction": value["direction"]})
        effects = {
            "provenance": {
                "source_archive": archive.name, "archive_sha256": digest,
                "source_member": "sources/run/analysis.json",
                "source_member_sha256": hashlib.sha256(raw).hexdigest(),
                "source_status": analysis["status"], "plan_hash": analysis["plan_hash"],
                "config_hash": analysis["config_hash"],
                "protocol_groups": 192, "inputs_per_condition": 768,
                "complete_generations": 18432, "condition_combinations": 24,
                "bootstrap": analysis["bootstrap"],
                "note": "Source-reported paired intervals retained without recomputation by this export script. Primary family has four contrasts. Secondary intervals are descriptive and unadjusted. All inputs remain in accuracy denominators.",
            },
            "primary": primary, "secondary_target_off": secondary,
        }
    assert len(rows) == 24 and len(primary) == 4 and len(secondary) == 12
    DATA.mkdir(exist_ok=True)
    with (DATA / "e2_conditions.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "e2_effects.json").write_text(json.dumps(effects, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def draw():
    effects = json.loads((DATA / "e2_effects.json").read_text(encoding="utf-8"))
    with (DATA / "e2_conditions.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 24 and len(effects["primary"]) == 4
    by_condition = {(r["checkpoint"], r["task"], r["condition"]): r for r in rows}
    for result in effects["secondary_target_off"]:
        key = result["metric"] + "_pct"
        clean = by_condition[(result["checkpoint"], result["task"], "clean")]
        off = by_condition[(result["checkpoint"], result["task"], "target_off")]
        assert abs(float(off[key]) - float(clean[key]) - result["mean"]) < 1e-10

    assert len(effects["secondary_target_off"]) == 12
    for result in effects["primary"]:
        checkpoint = result["checkpoint"]
        clean = float(by_condition[checkpoint, "lookup", "clean"]["D"])
        target = clean - float(by_condition[checkpoint, "lookup", "target_off"]["D"])
        control_effects = [clean - float(r["D"]) for r in rows
                           if r["checkpoint"] == checkpoint and r["task"] == "lookup"
                           and r["condition"].startswith("control_")]
        assert len(control_effects) == 3
        mean = target
        if result["contrast"] == "excess_over_controls":
            mean -= sum(control_effects) / len(control_effects)
        assert abs(mean - result["mean"]) < 1e-10

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 12,
        "xtick.labelsize": 11.5, "ytick.labelsize": 12,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": GRAY,
        "axes.linewidth": 0.7, "text.color": "#253833", "axes.labelcolor": "#253833",
        "xtick.color": GRAY, "ytick.color": "#253833",
    })
    fig = plt.figure(figsize=(7.4, 5.65), facecolor="white")
    top_axes = [fig.add_axes([.16, .693, .334, .219]),
                fig.add_axes([.61, .693, .354, .219])]
    for ax, contrast, title, color in zip(
        top_axes, ["dependence", "excess_over_controls"],
        ["(a) Target effect", "(b) Effect beyond controls"], [TEAL, BLUE]
    ):
        ax.set_title(title, loc="left", pad=10, fontweight="bold")
        for y, checkpoint in zip([1, 0], ["seed44", "seed46"]):
            result = next(r for r in effects["primary"] if r["checkpoint"] == checkpoint and r["contrast"] == contrast)
            mean, (lo, hi) = result["mean"], result["ci"]
            ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="D", color=color,
                        markersize=5.5, elinewidth=1.6, capsize=3, capthick=1.2, zorder=3)
            ax.annotate(f"{mean:.4f}", xy=(mean, y), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", color=color, fontsize=11.5, fontweight="bold")
        ax.set(xlim=(-.03, 1.25), ylim=(-.45, 1.65), yticks=[1, 0],
               yticklabels=["Qwen run 3", "Qwen run 5"] if contrast == "dependence" else [])
        ax.set_xlabel("Clean minus target off" if contrast == "dependence"
                      else "Target minus mean control effect", labelpad=4)
        ax.set_xticks([0, .3, .6, .9, 1.2])
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=2)
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
    fig.text(.16, .516, "(c) Generation accuracy after target removal", fontsize=12,
             fontweight="bold", va="center")
    ax = fig.add_axes([.16, .09, .804, .318])
    task_rows = [("seed44", "lookup"), ("seed46", "lookup"),
                 ("seed44", "history"), ("seed46", "history")]
    for offset, metric, color, marker in [(.21, "StrictEM", TEAL, "D"), (0, "SemR", BLUE, "o"), (-.21, "SemV", GOLD, "s")]:
        for i, (checkpoint, arm) in enumerate(task_rows):
            result = next(r for r in effects["secondary_target_off"] if (r["checkpoint"], r["task"], r["metric"]) == (checkpoint, arm, metric))
            mean, (lo, hi) = result["mean"], result["ci"]
            ax.errorbar(mean, 3-i+offset, xerr=[[mean-lo], [hi-mean]], fmt=marker,
                        color=color, ms=5.4, lw=1.45, capsize=2.7, capthick=1.0,
                        label={"StrictEM": "Complete output", "SemR": "State records", "SemV": "Validity"}[metric] if i == 0 else None, zorder=3)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.axhspan(1.5, 3.5, facecolor="#EFF5F2", zorder=0)
    ax.axhline(1.5, color=GRID, lw=.8)
    ax.set(ylim=(-.5, 3.5), xlim=(-4.3, 5.35), xticks=[-4, -2, 0, 2, 4],
           yticks=[3, 2, 1, 0],
           yticklabels=["Qwen run 3\nexplicit-state", "Qwen run 5\nexplicit-state", "Qwen run 3\nfull-history", "Qwen run 5\nfull-history"])
    ax.set_xlabel("Change in accuracy (percentage points)", labelpad=6)
    ax.grid(axis="x", color=GRID, lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=7)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), ncol=3, frameon=False,
              columnspacing=1.4, handletextpad=.5, fontsize=11.5, borderaxespad=0)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig12_e2_confirmation.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / "fig12_e2_confirmation.png", dpi=240)
    plt.close(fig)
    print("E2 figure: 4 primary contrasts, 12 secondary effects; all 24 conditions retained in CSV.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original E2 ZIP, to regenerate the aggregate data files")
    args = parser.parse_args()
    if args.archive:
        extract_source(args.archive)
    draw()
