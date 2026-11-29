"""Join EMA answers with Oura physiology and correlate stress items with it.

Join key: email + date (Oura sleep `day` is the morning the night ends, so
same-date sleep = the night before the survey). Because survey time-of-day
is unknown, same-day activity / heart rate may partly happen *after* the
survey, so previous-day versions (`*_prev`) are added too.

Targets (flipped from stored "good = high" to intensity, higher = more):
  stressed, overwhelmed, worried, and distress = mean of the three.

Correlations (Pearson, plus Spearman for overall):
  overall        all merged rows pooled (mixes between- and within-person)
  within_pooled  both variables centered on each person's own mean
  within_person  per-person r (people with >= MIN_N complete pairs), averaged
                 with Fisher z; t-test of z vs 0 across people; % of people
                 with r > 0
P-values are Benjamini-Hochberg FDR-adjusted within each level (q).

Inputs (data/): merged_answers.csv, flattened_dailySleep.csv,
  daily_bpm_summary.csv, extracted_activity.csv, extracted_oxygen.csv
Outputs:
  data/merged_ema_physio.csv                joined day-level table
  results/physio/corr_overall.csv
  results/physio/corr_within_pooled.csv
  results/physio/corr_within_person_summary.csv
  results/physio/corr_per_person_long.csv
  results/physio/summary_r_table.csv        r of each feature x target x level
Usage: python3 src/ema_physio_correlations.py [min_n]
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_correlations import ITEMS, DATA_DIR, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / 'results' / 'physio'
MIN_N = 30
TARGET_ITEMS = ['stressed', 'overwhelmed', 'worried']
TARGETS = TARGET_ITEMS + ['distress']
EXCLUDE_EMAILS = {'grp-smiles+000@hs.uci.edu', 'grp-smiles+test102@hs.uci.edu'}
EMAIL_FIX = {'aqu2@uci.edu': 'grp-smiles+104@hs.uci.edu'}  # per sleep file `name`


# ---------- small stats helpers (no scipy available) ----------
def _betacf(a, b, x, itmax=200, eps=3e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def t_pvalue(t, df):
    """Two-sided p-value of Student t."""
    if not np.isfinite(t) or df <= 0: return np.nan
    return _betai(df / 2, 0.5, df / (df + t * t))


def r_pvalue(r, n):
    if n < 4 or not np.isfinite(r): return np.nan
    r = min(max(r, -0.999999), 0.999999)
    return t_pvalue(r * math.sqrt((n - 2) / (1 - r * r)), n - 2)


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    pv = p[ok]; n = len(pv)
    if n:
        order = np.argsort(pv); ranked = pv[order] * n / np.arange(1, n + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(n); out[order] = np.minimum(ranked, 1); q[ok] = out
    return q


def corr(x, y, method='pearson'):
    m = x.notna() & y.notna()
    if m.sum() < 4 or x[m].std() == 0 or y[m].std() == 0: return np.nan, int(m.sum())
    xs, ys = x[m], y[m]
    if method == 'spearman':  # rank then Pearson (pandas' spearman needs scipy)
        xs, ys = xs.rank(), ys.rank()
    return xs.corr(ys), int(m.sum())


# ---------- data ----------
# replace "flattened_dailySleep.csv" later
def load_physio():
    sleep = pd.read_csv(DATA_DIR / 'flattened_dailySleep.csv').rename(columns={'day': 'date', 'score': 'sleep_score'})
    sleep = sleep[['email', 'date', 'sleep_score'] + [c for c in sleep if c.startswith('contrib_')]]
    sleep = sleep.rename(columns=lambda c: c.replace('contrib_', 'sleep_'))
    sleep = sleep.groupby(['email', 'date'], as_index=False).mean()

    bpm = pd.read_csv(DATA_DIR / 'daily_bpm_summary.csv')
    bpm = bpm.rename(columns={c: f'hr_{c}' for c in bpm if c not in ('email', 'date')})

    act = pd.read_csv(DATA_DIR / 'extracted_activity.csv')
    act = act.rename(columns={c: f'act_{c}' for c in act if c not in ('email', 'date')})

    ox = pd.read_csv(DATA_DIR / 'extracted_oxygen.csv')
    ox.loc[ox['avg_spo2_percentage'] <= 0, 'avg_spo2_percentage'] = np.nan  # 0% = no reading
    ox = ox.groupby(['email', 'date'], as_index=False)['avg_spo2_percentage'].mean()
    ox = ox.rename(columns={'avg_spo2_percentage': 'spo2_avg'})

    frames = {'sleep': sleep, 'hr': bpm, 'act': act, 'spo2': ox}
    for k, f in frames.items():
        f['email'] = f['email'].replace(EMAIL_FIX)
        f['date'] = pd.to_datetime(f['date'])
        assert not f.duplicated(['email', 'date']).any(), k
    return frames


def add_prev_day(f, cols):
    prev = f[['email', 'date'] + cols].copy()
    prev['date'] = prev['date'] + pd.Timedelta(days=1)
    return prev.rename(columns={c: f'{c}_prev' for c in cols})


def build_table():
    df, a = load(DATA_DIR / 'merged_answers.csv')
    ema = pd.concat([df[['email', 'date']], a], axis=1)
    ema = ema[~ema['email'].isin(EXCLUDE_EMAILS)]
    for t in TARGET_ITEMS:
        ema[t] = 6 - ema[t]          # higher = more stressed / overwhelmed / worried
    ema['distress'] = ema[TARGET_ITEMS].mean(axis=1)

    fr = load_physio()
    m = ema
    for k in ['sleep', 'hr', 'act', 'spo2']:
        m = m.merge(fr[k], on=['email', 'date'], how='left')
    for k in ['hr', 'act']:
        cols = [c for c in fr[k] if c not in ('email', 'date')]
        m = m.merge(add_prev_day(fr[k], cols), on=['email', 'date'], how='left')
    features = [c for c in m.columns if c.split('_')[0] in ('sleep', 'hr', 'act', 'spo2')]
    return m, features


# ---------- analysis ----------
def main():
    min_n = int(sys.argv[1]) if len(sys.argv) > 1 else MIN_N
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)

    m, features = build_table()
    m.to_csv(DATA_DIR / 'merged_ema_physio.csv', index=False)
    print(f"merged table: {len(m)} survey days, {m.email.nunique()} people")
    print("rows with data per source:", {k: int(m[[c for c in features if c.startswith(k + '_')]].notna().any(axis=1).sum())
                                         for k in ['sleep', 'hr', 'act', 'spo2']})

    # overall
    rows = []
    for t in TARGETS:
        for f in features:
            r, n = corr(m[f], m[t]); rs, _ = corr(m[f], m[t], 'spearman')
            rows.append({'target': t, 'feature': f, 'n': n, 'r': r, 'spearman': rs, 'p': r_pvalue(r, n)})
    overall = pd.DataFrame(rows); overall['q'] = bh(overall['p'])
    overall.round(4).to_csv(OUT_DIR / 'corr_overall.csv', index=False)

    # within, pooled (person-mean centered)
    cnt = m.groupby('email').size(); keep = cnt[cnt >= min_n].index
    w = m[m.email.isin(keep)].copy()
    cen = w.groupby('email')[features + TARGETS].transform(lambda x: x - x.mean())
    rows = []
    for t in TARGETS:
        for f in features:
            r, n = corr(cen[f], cen[t])
            k = w.loc[cen[f].notna() & cen[t].notna(), 'email'].nunique()
            rows.append({'target': t, 'feature': f, 'n': n, 'people': k, 'r': r, 'p': r_pvalue(r, n - k)})
    pooled = pd.DataFrame(rows); pooled['q'] = bh(pooled['p'])
    pooled.round(4).to_csv(OUT_DIR / 'corr_within_pooled.csv', index=False)

    # within, per person
    long = []
    for e, g in m.groupby('email'):
        for t in TARGETS:
            for f in features:
                r, n = corr(g[f], g[t])
                if n >= min_n and np.isfinite(r):
                    long.append({'email': e, 'target': t, 'feature': f, 'n': n, 'r': r})
    long = pd.DataFrame(long)
    long.round(4).to_csv(OUT_DIR / 'corr_per_person_long.csv', index=False)
    rows = []
    for (t, f), g in long.groupby(['target', 'feature']):
        z = np.arctanh(np.clip(g['r'], -0.999, 0.999)); k = len(z)
        tstat = z.mean() / (z.std(ddof=1) / math.sqrt(k)) if k > 2 and z.std() > 0 else np.nan
        rows.append({'target': t, 'feature': f, 'people': k, 'mean_r': np.tanh(z.mean()),
                     'median_r': g['r'].median(), 'pct_people_r_pos': round((g['r'] > 0).mean() * 100, 1),
                     'min_r': g['r'].min(), 'max_r': g['r'].max(), 'p': t_pvalue(tstat, k - 1)})
    person = pd.DataFrame(rows); person['q'] = bh(person['p'])
    person.round(4).to_csv(OUT_DIR / 'corr_within_person_summary.csv', index=False)

    # summary table: feature rows, target x level columns
    s = pd.concat([overall.assign(level='overall')[['level', 'target', 'feature', 'r', 'q']],
                   pooled.assign(level='within_pooled')[['level', 'target', 'feature', 'r', 'q']],
                   person.assign(level='within_person').rename(columns={'mean_r': 'r'})[['level', 'target', 'feature', 'r', 'q']]])
    wide = s.pivot_table(index='feature', columns=['level', 'target'], values='r')
    wide = wide.reindex(features)
    wide.round(3).to_csv(OUT_DIR / 'summary_r_table.csv')

    show = s[s.target == 'distress'].pivot_table(index='feature', columns='level', values=['r', 'q'])
    show = show.reindex(features).round(3)
    print(f"\nDistress (mean of stressed/overwhelmed/worried) vs physiology; within uses people with >= {min_n} survey days ({len(keep)} people)")
    print(show.to_string())
    print("\nAll results with q < 0.05:")
    sig = s[s.q < 0.05].sort_values(['level', 'q'])
    print(sig.round(3).to_string(index=False) if len(sig) else 'none')
    print(f"\nmax |r| per level/target:")
    print(s.assign(absr=s.r.abs()).groupby(['level', 'target']).apply(
        lambda g: g.loc[g.absr.idxmax(), ["feature", "r"]], include_groups=False).round(3).to_string())
    print(f"\nsaved to {OUT_DIR} and data/merged_ema_physio.csv")


if __name__ == '__main__':
    main()
