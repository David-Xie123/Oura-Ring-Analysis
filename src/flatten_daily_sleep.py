"""Flatten the Oura daily sleep export.

The `contributors` column holds a Python-dict string such as
  {'deep_sleep': 99, 'efficiency': 95, 'latency': 81, 'rem_sleep': 80,
   'restfulness': 97, 'timing': 65, 'total_sleep': 70}
Each key becomes its own column, prefixed `contrib_` (these are 1-100
contributor scores, not minutes). All other columns are kept as-is.
Rows identical in every column except `id` are de-duplicated (first kept).

Usage: python3 src/flatten_daily_sleep.py [input.csv] [output.csv]
Default: data/dailysleep_2024-10-11_2025-02-28.csv -> data/flattened_dailySleep.csv
"""
import ast
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
NESTED = 'contributors'


def parse(cell):
    if pd.isna(cell) or str(cell).strip() in ('', 'None', '{}'):
        return {}
    return ast.literal_eval(str(cell))


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / 'dailysleep_2024-10-11_2025-02-28.csv'
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA_DIR / 'flattened_dailySleep.csv'

    df = pd.read_csv(src)
    parsed = df[NESTED].apply(parse)
    contrib = pd.json_normalize(parsed.tolist()).add_prefix('contrib_')
    contrib.index = df.index

    front = ['email', 'name', 'participant_id', 'group', 'day', 'timestamp', 'score']
    rest = [c for c in df.columns if c not in front + [NESTED]]
    out = pd.concat([df[front], contrib, df[rest]], axis=1)
    out = out.sort_values(['email', 'day', 'id']).reset_index(drop=True)

    # Drop repeated records: same values in every column except `id`.
    value_cols = [c for c in out.columns if c != 'id']
    dup = out.duplicated(value_cols, keep='first')
    if dup.any():
        print(f"removed {dup.sum()} duplicate row(s) (identical except id):")
        print(out.loc[dup, ['email', 'day', 'score', 'id']].to_string(index=False))
    out = out[~dup].reset_index(drop=True)
    out.to_csv(dst, index=False)

    print(f"read {len(df)} rows from {src.name}; wrote {len(out)} rows x {out.shape[1]} cols to {dst.name}")
    print("columns:", list(out.columns))
    print("empty contributors:", (parsed.str.len() == 0).sum())
    print("missing values per column:", out.isna().sum()[out.isna().sum() > 0].to_dict() or 'none')
    left = out[out.duplicated(['email', 'day'], keep=False)]
    print("email+day pairs still repeated (values differ, kept):", len(left) // 2 if len(left) else 0)
    if len(left):
        print(left.to_string(index=False))


if __name__ == '__main__':
    main()
