"""Recreate the structural-extension figure from the included unrounded CSV.

Run from any directory with Python 3 and matplotlib installed:
    python code/make_structural_extension_figure.py

All five checkpoints share the same 768 inputs from 96 protocol groups.
Runs 3 and 5 reuse the clean outputs in the N1 intervention experiment.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "new_experiments" / "n2_metrics.csv"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

with CSV.open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))

def values(metric):
    chosen = {row["model"]: float(row["percent"]) for row in rows
              if row["slice"] == "all" and row["metric"] == metric}
    return np.array([chosen[f"seed{seed}"] for seed in range(42, 47)])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.titlesize": 14.5,
    "axes.labelsize": 14,
    "xtick.labelsize": 13.5,
    "ytick.labelsize": 14,
    "legend.fontsize": 13.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#69716E",
    "text.color": "#172C31",
    "axes.labelcolor": "#172C31",
    "xtick.color": "#46534F",
    "ytick.color": "#172C31",
    "savefig.facecolor": "white",
})

# Fonts remain readable at the manuscript's full text width.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.75), sharey=True)
fig.subplots_adjust(left=0.14, right=0.98, top=0.87, bottom=0.28, wspace=0.27)
y = np.arange(5)[::-1]
labels = [f"Run {i}" for i in range(1, 6)]

panels = [
    (axes[0], "(a) Output accuracy", "Accuracy (%)", "StrictEM", "SemV",
     "Complete output", "Validity", "#487FA5", "#008C80", (0, 65), [0, 20, 40, 60]),
    (axes[1], "(b) Decision errors", "Class-specific error (%)", "FA", "FR",
     "False acceptance", "False rejection", "#A57C2B", "#B55953", (-4, 105), [0, 25, 50, 75, 100]),
]
for ax, title, xlabel, m1, m2, label1, label2, color1, color2, limits, ticks in panels:
    v1, v2 = values(m1), values(m2)
    for yy, a, b in zip(y, v1, v2):
        ax.plot([a, b], [yy, yy], color="#D7DEDC", lw=1.5, zorder=1)
    ax.scatter(v1, y, marker="o", s=60, color=color1, edgecolor="white",
               linewidth=0.7, label=label1, zorder=3)
    ax.scatter(v2, y, marker="D", s=51, color=color2, edgecolor="white",
               linewidth=0.7, label=label2, zorder=3)
    for yy, a, b in zip(y, v1, v2):
        ax.annotate(f"{a:.1f}", (a, yy), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top", fontsize=12.5)
        ax.annotate(f"{b:.1f}", (b, yy), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", fontsize=12.5)
    ax.set_title(title, pad=21, loc="left")
    ax.set_xlabel(xlabel, labelpad=9)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-0.9, 4.6)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.grid(axis="x", color="#E3E8E6", linewidth=0.75, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.25),
              frameon=False, handletextpad=0.4, labelspacing=0.45, borderaxespad=0)

for extension in ("pdf", "png"):
    target = OUT / f"fig14_structural_extension.{extension}"
    fig.savefig(target, dpi=220, bbox_inches="tight", pad_inches=0.05,
                metadata={"Creator": "make_structural_extension_figure.py"} if extension == "pdf" else None)
    print(target)
plt.close(fig)
