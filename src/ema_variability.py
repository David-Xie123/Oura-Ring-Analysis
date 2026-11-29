"""Per-person emotional variability from EMA answers.

For each person: std (sample, ddof=1) of each of the 12 items across their
days, then the mean of those 12 stds = overall variability score.
People with fewer than MIN_N responses are kept but marked low_n=True.

Outputs (results/variability/):
  person_item_std.csv   one row per person: n, 12 item stds, mean_std, rank
Usage: python3 src/ema_variability.py [path/to/merged_answers.csv] [min_n]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_correlations import ITEMS, DATA_DIR, load  # noqa: E402

MIN_N = 30
OUT_DIR = Path(__file__).resolve().parent.parent / 'results' / 'variability'


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / 'merged_answers.csv'
    min_n = int(sys.argv[2]) if len(sys.argv) > 2 else MIN_N
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

    df, answers = load(path)
    answers['email'] = df['email'].values
    g = answers.groupby('email')[ITEMS]
    std = g.std(ddof=1)
    out = pd.concat([g.size().rename('n'), std], axis=1)
    out['mean_std'] = std.mean(axis=1)
    out['low_n'] = out['n'] < min_n
    out = out.sort_values('mean_std', ascending=False)
    ok = ~out['low_n']
    out.loc[ok, 'rank'] = range(1, ok.sum() + 1)
    out.round(3).to_csv(OUT_DIR / 'person_item_std.csv')

    show = out.rename(index=lambda e: e.split('+')[-1].split('@')[0]).round(2)
    print(f"Per-person std (sorted by mean_std; low_n = fewer than {min_n} responses):")
    print(show.to_string())
    print(f"\nAmong people with n >= {min_n}: mean_std median "
          f"{out.loc[ok, 'mean_std'].median():.2f}, range "
          f"{out.loc[ok, 'mean_std'].min():.2f} - {out.loc[ok, 'mean_std'].max():.2f}")
    print("\nMedian item std across people (n >= min_n):")
    print(out.loc[ok, ITEMS].median().round(2).sort_values().to_string())
    print(f"\nsaved to {OUT_DIR / 'person_item_std.csv'}")


if __name__ == '__main__':
    main()
