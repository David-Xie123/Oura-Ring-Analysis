"""Plot overall correlation of one EMA item with Oura device features (deck slide 8).

Reads results/physio/corr_overall.csv (written by ema_physio_correlations.py)
and draws a horizontal bar chart of Pearson r for each same-day device feature,
sorted by r. Bars with FDR-adjusted q < 0.05 are orange, the rest gray.
The r value is appended to each feature label.

Usage:
  uv run src/plot_overall_corr.py                      # stressed -> results/deck/overall_corr_stressed.png
  uv run src/plot_overall_corr.py --target worried
  uv run src/plot_overall_corr.py --include-prev        # also plot previous-day features
  uv run src/plot_overall_corr.py --out my_plot.png --dpi 300
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

LABELS = {
    'score': 'Sleep score',
    'avg_bpm': 'Avg heart rate', 'min_bpm': 'Min heart rate', 'max_bpm': 'Max heart rate',
    'median_bpm': 'Median heart rate', 'percentile_25': 'HR 25th pct',
    'active_calories': 'Active calories', 'average_met_minutes': 'Avg MET',
    'low_activity_met_minutes': 'Low activity', 'medium_activity_met_minutes': 'Medium activity',
    'high_activity_met_minutes': 'High activity', 'avg_spo2_percentage': 'Blood oxygen (SpO2)',
}

SIG = '#E0662A'    # orange: q < 0.05
NONSIG = '#8C9AA6'  # gray
INK, MUTED, GRID = '#1B2631', '#5B6B78', '#D9E2E6'


def label(feature):
    prev = feature.endswith('_prev')
    base = LABELS.get(feature.removesuffix('_prev'), feature)
    return base + (' (prev. day)' if prev else '')


def signed(r):
    return ('+' if r > 0 else '−' if r < 0 else '') + f'{abs(r):.2f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='stress_level', help='stressed, overwhelmed, worried or distress')
    ap.add_argument('--input', default=ROOT / 'data' / 'corr_overall.csv', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--alpha', type=float, default=0.05, help='p threshold for "significant"')
    ap.add_argument('--include-prev', action='store_true', help='also show previous-day features')
    ap.add_argument('--dpi', type=int, default=200)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df = df[df['target'] == args.target]
    if df.empty:
        raise SystemExit(f"no rows for target '{args.target}' in {args.input}")
    if not args.include_prev:
        df = df[~df['feature'].str.endswith('_prev')]
    df = df.dropna(subset=['r']).sort_values('r').reset_index(drop=True)
    sig = df['p-value'] < args.alpha

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 2.0))
    ax.barh(range(len(df)), df['r'], height=0.62,
            color=[SIG if s else NONSIG for s in sig], edgecolor='white', linewidth=1)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"{label(f)}  {signed(r)}" for f, r in zip(df['feature'], df['r'])], color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)

    lim = max(0.2, (df['r'].abs().max() // 0.05 + 1) * 0.05)
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: signed(v) if v else '0'))
    ax.grid(axis='x', color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ['top', 'right', 'left', 'bottom']:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='both', length=0, colors=MUTED)
    ax.tick_params(axis='y', colors=INK)

    n_lo, n_hi = int(df['n'].min()), int(df['n'].max())
    ax.set_title(f"Pearson r with {args.target}, all check-in days (n = {n_lo:,}–{n_hi:,})",
                 color=INK, fontsize=12, loc='left', pad=12)
    ax.set_xlabel(f"r   (positive = more {args.target} when the feature is higher)", color=MUTED)
    ax.legend(handles=[Patch(color=SIG, label=f'Significant (p < {args.alpha:g})'),
                       Patch(color=NONSIG, label='Not significant')],
              loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)

    out = args.out or ROOT / 'doc' / f'overall_corr_{args.target}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=args.dpi, facecolor='white')
    print(f"saved {out}  ({len(df)} features, {int(sig.sum())} significant)")


if __name__ == '__main__':
    main()
