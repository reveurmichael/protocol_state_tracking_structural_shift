"""Reproduce E3 original-task effect figures from exported archived aggregates.

Default: read data/e3_effects.json and produce English vector PDF/PNG.
To refresh the export, supply --analysis PATH to the frozen analysis.json.
This script does not run inference, resample intervals, or execute archive code.
"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'e3_effects.json'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
TEAL, BLUE, GRAY, GRID = '#187F72', '#557A9C', '#606B67', '#E1E7E4'
INK = '#253833'
METRICS = ('StrictEM', 'SemV', 'SemR', 'FR', 'FA')
CHECKPOINTS = ('seed44', 'seed46')
SPLITS = ('test_id', 'test_family_ood', 'test_length_ood')


def export_source(path):
    raw = path.read_bytes()
    source = json.loads(raw)
    assert source['generated_outputs'] == 6240
    assert source['additional_length_generation'] == 0
    rows = []
    for checkpoint in CHECKPOINTS:
        for split in SPLITS:
            result = source['results'][checkpoint][split]
            for metric in METRICS:
                clean, off = result['clean'][metric], result['target_off'][metric]
                effect = result['deltas'][metric]
                assert abs(off['percent'] - clean['percent'] - effect['delta_pp']) < 1e-10
                rows.append({
                    'checkpoint': checkpoint, 'split': split, 'metric': metric,
                    'input_count': result['count'], 'protocols': result['protocols'],
                    'clean': clean, 'target_off': off,
                    'difference_pp': effect['delta_pp'],
                    'interval_95_pp': effect['interval_95_pp'],
                    'higher_is_better': metric not in ('FR', 'FA'),
                })
    export = {
        'provenance': {
            'source': 'e3_original_backtest_v1/analysis.json',
            'source_sha256': hashlib.sha256(raw).hexdigest(),
            'source_status': source['status'],
            'plan_hash': source['definitions']['plan_hash'],
            'config_hash': source['config_hash'],
            'scope': source['scope'],
            'comparison': 'target_off minus clean',
            'units': 'percentage_points',
            'bootstrap': source['definitions']['statistics'],
            'length_relation': 'Exact nested Family subset; no additional generation',
            'note': ('All reported paired 95% percentile intervals are retained at source precision. '
                     'The source metadata labels Length as point-estimate-only, but the frozen '
                     'analyzer and archived delta results provide exploratory bootstrap intervals; '
                     'the figure uses those archived intervals. No multiplicity adjustment is applied. '
                     'Family and Length overlap and are not independent replications.'),
        },
        'effects': rows,
    }
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text(json.dumps(export, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def draw():
    source = json.loads(DATA.read_text(encoding='utf-8'))
    rows = source['effects']
    assert len(rows) == 30
    lookup = {(r['checkpoint'], r['split'], r['metric']): r for r in rows}
    for row in rows:
        assert abs(row['target_off']['percent'] - row['clean']['percent'] - row['difference_pp']) < 1e-10
        lo, hi = row['interval_95_pp']
        assert lo - 1e-9 <= row['difference_pp'] <= hi + 1e-9
    plt.rcParams.update({
        'font.family': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 12.7, 'axes.titlesize': 13.8, 'axes.labelsize': 12.5,
        'xtick.labelsize': 11.8, 'ytick.labelsize': 12.7,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.edgecolor': GRAY, 'axes.linewidth': .7,
        'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': GRAY, 'ytick.color': INK,
        'axes.unicode_minus': False,
    })
    fig = plt.figure(figsize=(7.4, 4.45), facecolor='white')
    axes = [fig.add_axes([.252, .176, .338, .654]),
            fig.add_axes([.648, .176, .338, .654])]
    ys = [4.0, 3.0, 2.0, .45, -.55]
    labels = ['Complete output', 'Validity', 'State records', 'False rejection', 'False acceptance']
    titles = ['(a) Family OOD', '(b) Length subset']
    subs = ['100 protocols; 1,200 inputs', '52 protocols; 220 inputs']
    accuracy = 'Accuracy (higher is better)'
    errors = 'Error rate (lower is better)'
    xlabel = 'Change after target removal (percentage points)'
    note = 'Points: paired changes; bars: exploratory 95% intervals'
    handles = [Line2D([0], [0], color=TEAL, marker='o', ls='none', ms=6.1, label='Qwen run 3'),
               Line2D([0], [0], color=BLUE, marker='s', ls='none', ms=5.7, label='Qwen run 5')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.62, 1.01), ncol=2,
               frameon=False, fontsize=12.5, handletextpad=.4, columnspacing=2.0)
    for j, (ax, split) in enumerate(zip(axes, SPLITS[1:])):
        ax.set_title(titles[j], loc='left', pad=21, fontweight='bold')
        ax.text(0, 1.025, subs[j], transform=ax.transAxes, fontsize=11.7, color=GRAY, va='bottom')
        ax.set_xlim(-16, 20)
        ax.set_ylim(-1.1, 4.9)
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_yticks(ys)
        ax.set_yticklabels(labels if j == 0 else [''] * 5)
        ax.axvline(0, color=GRAY, lw=1.0, zorder=1)
        ax.axhline(1.25, color=GRID, lw=1.05, zorder=0)
        ax.grid(axis='x', color=GRID, lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0, pad=9)
        ax.tick_params(axis='x', length=3, pad=5)
        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        for checkpoint, color, marker, offset in [('seed44', TEAL, 'o', .16), ('seed46', BLUE, 's', -.16)]:
            for y, metric in zip(ys, METRICS):
                row = lookup[(checkpoint, split, metric)]
                value = row['difference_pp']; lo, hi = row['interval_95_pp']
                ax.errorbar(value, y + offset,
                            xerr=[[max(0., value-lo)], [max(0., hi-value)]],
                            fmt=marker, color=color, ms=5.6, elinewidth=1.6,
                            capsize=3.1, capthick=1.1, zorder=3)
    # Group descriptions sit above the corresponding metric rows, not over data.
    axes[0].text(-.705, 4.74, accuracy, transform=axes[0].get_yaxis_transform(),
                 fontsize=11.7, fontweight='bold', va='center', ha='left')
    axes[0].text(-.705, 1.14, errors, transform=axes[0].get_yaxis_transform(),
                 fontsize=11.7, fontweight='bold', va='center', ha='left')
    fig.text(.62, .069, xlabel, ha='center', fontsize=12.5)
    fig.text(.62, .012, note, ha='center', fontsize=11.7, color=GRAY)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.canvas.get_width_height()
    text_overflow = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -.5 or box.x1 > fw+.5 or box.y0 < -.5 or box.y1 > fh+.5:
            text_overflow.append(text.get_text())
    if text_overflow:
        raise RuntimeError('Text outside figure canvas: ' + repr(text_overflow))
    stem = 'fig13_e3_backtest'
    fig.savefig(FIGURES / (stem + '.pdf'), bbox_inches=None)
    fig.savefig(FIGURES / (stem + '.png'), dpi=240, bbox_inches=None)
    plt.close(fig)
    print(stem, ': 20 plotted effects, 30 retained effects including ID; checked text bounds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, help='Refresh aggregates from the archived E3 analysis JSON')
    args = parser.parse_args()
    if args.analysis:
        export_source(args.analysis)
    draw()
