"""Basic stats and correlation sanity check for EMA survey answers.

Reads data/merged_answers.csv (columns: email, date, answer_value), where
answer_value is a comma-separated string of 12 ints (1-5) in this order:
  healthy, content, tired, overwhelmed, cheerful, lonely, sad, angry,
  excited, worried, stressed, safe
Per README.txt, values are coded "good = higher", so negative items are
reverse-scored as stored.

Outputs (written to data/):
  ema_corr_raw.csv        Pearson correlations on values as stored
  ema_corr_intensity.csv  Pearson correlations with negative items flipped
                          back (6 - x) so higher = more of that feeling

Usage:  python3 src/ema_correlations.py [path/to/merged_answers.csv]
"""
import sys
from pathlib import Path

import pandas as pd

ITEMS = ['healthy', 'content', 'tired', 'overwhelmed', 'cheerful', 'lonely',
         'sad', 'angry', 'excited', 'worried', 'stressed', 'safe']
NEGATIVE = ['tired', 'overwhelmed', 'lonely', 'sad', 'angry', 'worried', 'stressed']

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'


def load(path):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    parts = df['answer_value'].astype(str).str.split(',')
    bad = parts.str.len() != len(ITEMS)
    if bad.any():
        print(f"WARNING: dropping {bad.sum()} rows without {len(ITEMS)} values")
    df, parts = df[~bad].reset_index(drop=True), parts[~bad]
    answers = pd.DataFrame(parts.tolist(), columns=ITEMS).apply(pd.to_numeric, errors='coerce')
    return df, answers


def basic_stats(df, answers):
    print(f"rows: {len(df)}")
    print(f"null cells: {df.isna().sum().to_dict()}")
    print(f"unique emails: {df['email'].nunique()}")
    print(f"unique dates: {df['date'].nunique()}")
    lo, hi = df['date'].min(), df['date'].max()
    print(f"date range: {lo.date()} -> {hi.date()} ({(hi - lo).days} days)")
    print(f"duplicate email-date rows: {df.duplicated(['email', 'date']).sum()}")
    print("rows per month:")
    print(df['date'].dt.to_period('M').value_counts().sort_index().to_string())

    per = df.groupby('email').agg(n=('date', 'size'), first=('date', 'min'), last=('date', 'max'))
    per['span_days'] = (per['last'] - per['first']).dt.days
    print("\nresponses per email:")
    print(per['n'].describe().round(1).to_string())
    print("\nfewest responses:")
    print(per.sort_values('n').head(5).to_string())

    print(f"\nnon-numeric answers: {answers.isna().sum().sum()}")
    print(f"answer range: {answers.min().min()} - {answers.max().max()}")
    print(f"rows with all 12 answers identical: {(answers.nunique(axis=1) == 1).sum()}")
    print("\nper-item stats (as stored, good = high):")
    print(answers.describe().round(2).T[['mean', 'std', 'min', 'max']].to_string())


def to_flip(answers):
    flipped = answers.copy()
    flipped[NEGATIVE] = 6 - flipped[NEGATIVE]
    return flipped


def within_person(df, answers):
    centered = answers.copy()
    centered['email'] = df['email'].values
    return centered.groupby('email')[ITEMS].transform(lambda x: x - x.mean())


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / 'merged_answers.csv'
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)

    df, answers = load(path)
    basic_stats(df, answers)

    raw = answers.corr()
    flip = to_flip(answers).corr()
    print("\nPearson, as stored (good = high):\n", raw.round(2))
    print("\nPearson, negatives flipped (higher = more of feeling):\n", flip.round(2))
    print("\nSpearman, as stored:\n", answers.corr('spearman').round(2))
    print("\nWithin-person (person-mean-centered), as stored:\n",
          within_person(df, answers).corr().round(2))

    out_dir = path.parent
    raw.round(3).to_csv(out_dir / 'ema_corr_raw.csv')
    flip.round(3).to_csv(out_dir / 'ema_corr_intensity.csv')
    print(f"\nsaved ema_corr_raw.csv and ema_corr_intensity.csv to {out_dir}")


if __name__ == '__main__':
    main()
