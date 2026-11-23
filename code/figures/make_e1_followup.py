"""Plot supplied E1 audit aggregates; no model inference or raw-output rescoring.

Source and scope are documented in code/e1_followup/README.md.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)
with (ROOT / 'data' / 'e1_pilot_summary.csv').open(encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))

# Check transcription against the independently reported paired counts.
for row in rows[1:]:
    delta = 100 * (int(row['em_repaired']) - int(row['em_regressed'])) / 96
    assert abs(delta - float(row['em_delta_pp'])) <= 0.0051
    for arm in ['initial', 'state']:
        semv = 100 * (96 - int(row[f'fr_{arm}']) - int(row[f'fa_{arm}'])) / 96
        assert abs(semv - float(row[f'{arm}_hint_semv'])) <= 0.0051

TEAL, BLUE, GOLD, RED = '#187F72', '#557A9C', '#C99A42', '#B35D57'
GRAY, GRID = '#606B67', '#E1E7E4'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                    'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11.5,
                    'ytick.labelsize': 12, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.65), gridspec_kw={'width_ratios': [1.65, 1]},
                         layout='constrained')
ax = axes[0]
conds = [('full_history_semv', 'Full history', GRAY, 'o'),
         ('lookup_semv', 'State + single event', TEAL, 'D'),
         ('initial_hint_semv', 'History + initial note', GOLD, 's'),
         ('state_hint_semv', 'History + state note', BLUE, '^')]
y = np.arange(6)
for offset, (key, label, color, marker) in zip([-.21, -.07, .07, .21], conds):
    ax.scatter([float(r[key]) for r in rows], y + offset, s=35, marker=marker,
               color=color, label=label, zorder=3, edgecolor='white', linewidth=.4)
ax.set(yticks=y, yticklabels=['Base', 'Run 1', 'Run 2', 'Run 3', 'Run 4', 'Run 5'],
       xlim=(44, 97), xticks=[50, 60, 70, 80, 90], xlabel='Semantic validity accuracy (%)',
       ylabel='Qwen checkpoint / run', title='(a) Four task conditions')
ax.set_ylim(5.55, -.55)
ax.legend(loc='lower center', bbox_to_anchor=(.52, 1.12), ncol=2, frameon=False,
          fontsize=11, columnspacing=.85, handletextpad=.4)
ax = axes[1]
vals = np.array([float(r['em_delta_pp']) for r in rows[1:]])
y = np.arange(5)
ax.axvline(0, color=GRAY, lw=.8)
ax.hlines(y, vals, 0, color=RED, lw=2)
ax.scatter(vals, y, s=40, color=RED, zorder=3)
for yy, value in zip(y, vals):
    ax.annotate(f'{value:.2f}', (value, yy), xytext=(-7, 0), textcoords='offset points',
                ha='right', va='center', fontsize=11.5)
ax.set(yticks=y, yticklabels=['Run 1', 'Run 2', 'Run 3', 'Run 4', 'Run 5'], xlim=(-13, .6),
       xticks=[-10, -5, 0], xlabel='Change in StrictEM (pp)',
       title='(b) Matched history task')
ax.set_ylim(4.55, -.55)
ax.text(.5, 1.12, 'State note minus initial note', transform=ax.transAxes,
        ha='center', fontsize=10.5, color=GRAY)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color(GRAY)
    ax.grid(axis='x', color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
for ext in ['pdf', 'png']:
    fig.savefig(ROOT / 'figures' / f'fig11_state_followup.{ext}', dpi=200,
                bbox_inches='tight', pad_inches=.08, facecolor='white')
plt.close(fig)
print('Figure generated; paired-count and accuracy checks passed for all five runs.')
