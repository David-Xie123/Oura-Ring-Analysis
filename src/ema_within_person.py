"""Within-person correlation of EMA items + per-person consistency check.

For each person with >= MIN_N responses, compute the 12x12 Pearson correlation
of their own daily answers (values as stored: good = high, negative items
reverse-scored per README). Then flag people whose answers look contradictory,
e.g. someone who may have misread the scale direction for negative items.

What "consistent" looks like in the stored coding:
  * every item points the "good" direction, so nearly all pairs should be >= 0
  * positive-vs-negative block correlation (e.g. cheerful vs sad) should be > 0
  * within-block pairs (worried vs stressed) should be > 0
  * on a single day, "a lot cheerful" (cheerful>=4) together with "a lot sad"
    (sad<=2) is a contradictory row

Outputs (results/within_person/):
  per_person_corr_long.csv     email, item_a, item_b, r, n (one row per pair)
  per_person_corr_wide.csv     one row per person, one column per item pair
  avg_within_person_corr.csv   Fisher-z average of per-person matrices
  pooled_within_person_corr.csv  correlation of person-mean-centered data
  person_flags.csv             consistency metrics + flag per person
Usage: python3 src/ema_within_person.py [path/to/merged_answers.csv] [min_n]
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_correlations import ITEMS, NEGATIVE, DATA_DIR, load  # noqa: E402

MIN_N = 30
POSITIVE = [i for i in ITEMS if i not in NEGATIVE]
OUT_DIR = Path(__file__).resolve().parent.parent / 'results' / 'within_person'

# opposite-feeling pairs: (positive, negative). Contradiction = pos >= 4 & neg <= 2
# Only clearly incompatible feelings; e.g. content+stressed or safe+worried can
# genuinely co-occur, so they are not used to count contradictory days.
OPPOSITE_PAIRS = [('cheerful', 'sad'), ('content', 'sad'), ('excited', 'sad'),
                  ('cheerful', 'angry')]
LOW_VAR_SHARE = 0.9  # item is "near-constant" if one value covers >= 90% of days
SAME_PAIRS = [('worried', 'stressed'), ('overwhelmed', 'stressed'), ('lonely', 'sad'),
              ('cheerful', 'excited'), ('content', 'cheerful')]


def short_id(email):
    return email.split('+')[-1].split('@')[0]


def fisher_mean(rs):
    rs = np.clip(np.asarray(rs, float), -0.999, 0.999)
    rs = rs[~np.isnan(rs)]
    return np.tanh(np.arctanh(rs).mean()) if len(rs) else np.nan


def person_metrics(a):
    c = a.corr()
    share = a.apply(lambda col: col.value_counts(normalize=True).iloc[0])
    low_var = [i for i in ITEMS if share[i] >= LOW_VAR_SHARE]
    pos_ok = [i for i in POSITIVE if i not in low_var]
    neg_ok = [i for i in NEGATIVE if i not in low_var]
    # cross-block r only over items with enough variation to be meaningful
    cross = [c.loc[p, n] for p in pos_ok for n in neg_ok]
    all_pairs = [c.loc[x, y] for x, y in combinations(ITEMS, 2)]
    m = {
        'n': len(a),
        'near_constant_items': ','.join(low_var),
        'n_usable_neg_items': len(neg_ok),
        'mean_pos_items': a[POSITIVE].mean().mean(),
        'mean_neg_items': a[NEGATIVE].mean().mean(),
        'pct_identical_rows': round((a.nunique(axis=1) == 1).mean() * 100, 1),
        'mean_r_all_pairs': fisher_mean(all_pairs),
        'mean_r_pos_vs_neg': fisher_mean(cross),
        'mean_r_within_pos': fisher_mean([c.loc[x, y] for x, y in combinations(POSITIVE, 2)]),
        'mean_r_within_neg': fisher_mean([c.loc[x, y] for x, y in combinations(NEGATIVE, 2)]),
        'pct_pairs_negative_r': round(np.nanmean(np.array(all_pairs) < -0.1) * 100, 1),
    }
    for x, y in OPPOSITE_PAIRS + SAME_PAIRS:
        m[f'r_{x}_{y}'] = c.loc[x, y]
    contra = np.zeros(len(a), bool)
    for p, n in OPPOSITE_PAIRS:
        contra |= ((a[p] >= 4) & (a[n] <= 2)).values
    m['pct_contradictory_days'] = round(contra.mean() * 100, 1)
    return m, c


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / 'merged_answers.csv'
    min_n = int(sys.argv[2]) if len(sys.argv) > 2 else MIN_N
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

    df, answers = load(path)
    answers['email'] = df['email'].values
    counts = answers['email'].value_counts()
    keep = counts[counts >= min_n].index
    print(f"{len(keep)} of {len(counts)} people have >= {min_n} responses "
          f"({counts[keep].sum()} of {len(answers)} rows); excluded: "
          + ', '.join(f"{short_id(e)}({n})" for e, n in counts[counts < min_n].items()))

    long_rows, metrics, mats = [], [], []
    for email in sorted(keep):
        a = answers.loc[answers['email'] == email, ITEMS]
        m, c = person_metrics(a)
        metrics.append({'email': email, **m})
        mats.append(c.values)
        for x, y in combinations(ITEMS, 2):
            long_rows.append({'email': email, 'item_a': x, 'item_b': y, 'r': c.loc[x, y], 'n': len(a)})

    long = pd.DataFrame(long_rows)
    long.round(3).to_csv(OUT_DIR / 'per_person_corr_long.csv', index=False)
    wide = long.assign(pair=long.item_a + '__' + long.item_b).pivot(index='email', columns='pair', values='r')
    wide.round(3).to_csv(OUT_DIR / 'per_person_corr_wide.csv')

    z = np.arctanh(np.clip(np.stack(mats), -0.999, 0.999))
    avg = pd.DataFrame(np.tanh(np.nanmean(z, axis=0)), index=ITEMS, columns=ITEMS)
    np.fill_diagonal(avg.values, 1.0)
    avg.round(3).to_csv(OUT_DIR / 'avg_within_person_corr.csv')

    sub = answers[answers['email'].isin(keep)]
    pooled = sub.groupby('email')[ITEMS].transform(lambda x: x - x.mean()).corr()
    pooled.round(3).to_csv(OUT_DIR / 'pooled_within_person_corr.csv')

    flags = pd.DataFrame(metrics).set_index('email')
    # group reference for contradictory-day rate (robust z)
    cd = flags['pct_contradictory_days']
    mad = (cd - cd.median()).abs().median() or 1
    flags['contradictory_days_robust_z'] = ((cd - cd.median()) / (1.4826 * mad)).round(2)
    reasons = []
    for e, r in flags.iterrows():
        why = []
        if r.n_usable_neg_items >= 3 and r.mean_r_pos_vs_neg < 0.05:
            why.append('positive and negative feelings do not move in opposite directions')
        if r.r_worried_stressed < 0.1:
            why.append('worried and stressed disagree')
        if r.mean_r_within_pos < 0.1:
            why.append('positive items do not agree with each other')
        if r.pct_contradictory_days > 10:
            why.append('frequent days that are both "a lot" happy and "a lot" sad/angry')
        if r.n_usable_neg_items <= 4:
            why.append('several items near-constant (low engagement, r unreliable)')
        if r.pct_identical_rows > 20:
            why.append('many straight-line answers')
        reasons.append('; '.join(why))
    flags['flag'] = [bool(x) for x in reasons]
    flags['reason'] = reasons
    flags = flags.sort_values('mean_r_pos_vs_neg')
    flags.round(3).to_csv(OUT_DIR / 'person_flags.csv')

    print("\nAverage of per-person matrices (Fisher z), as stored:\n", avg.round(2))
    cols = ['n', 'mean_r_pos_vs_neg', 'mean_r_within_pos', 'mean_r_within_neg', 'r_cheerful_sad',
            'r_worried_stressed', 'pct_pairs_negative_r', 'pct_contradictory_days',
            'mean_pos_items', 'mean_neg_items', 'near_constant_items', 'flag']
    short = flags[cols].rename(index=short_id)
    print("\nPer-person consistency (sorted by pos-vs-neg r):\n", short.round(2).to_string())
    print("\nFlagged:\n", flags.loc[flags.flag, ['reason']].to_string() if flags.flag.any() else 'none')
    print(f"\nsaved to {OUT_DIR}")


if __name__ == '__main__':
    main()
