"""Collect stress-only numbers for the project deck into results/deck/deck_data.json.
Run after ema_physio_correlations.py (uses data/merged_ema_physio.csv and
results/physio/*). Stress is on intensity scale: 1 = not at all, 5 = a lot.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_correlations import load, ITEMS, NEGATIVE, DATA_DIR

ROOT = Path(__file__).resolve().parent.parent
PH = ROOT / 'results' / 'physio'
LABELS = {
 'score': 'Sleep score', 'sleep_deep_sleep': 'Deep sleep', 'sleep_efficiency': 'Sleep efficiency',
 'sleep_latency': 'Sleep latency', 'sleep_rem_sleep': 'REM sleep', 'sleep_restfulness': 'Restfulness',
 'sleep_timing': 'Sleep timing', 'sleep_total_sleep': 'Total sleep',
 'hr_avg_bpm': 'Avg heart rate', 'hr_min_bpm': 'Min heart rate', 'hr_max_bpm': 'Max heart rate',
 'hr_median_bpm': 'Median heart rate', 'hr_percentile_25': 'HR 25th pct',
 'act_active_calories': 'Active calories', 'act_average_met_minutes': 'Avg MET',
 'act_low_activity_met_minutes': 'Low activity', 'act_medium_activity_met_minutes': 'Medium activity',
 'act_high_activity_met_minutes': 'High activity', 'spo2_avg': 'Blood oxygen (SpO2)'}
FEATS = list(LABELS)

df, a = load(DATA_DIR / 'merged_answers.csv')
I = a.copy(); I[NEGATIVE] = 6 - I[NEGATIVE]
out = {}
out['overview'] = {'rows': len(df), 'people': int(df.email.nunique()),
  'first': str(pd.to_datetime(df.date).min().date()), 'last': str(pd.to_datetime(df.date).max().date()),
  'days': int((pd.to_datetime(df.date).max() - pd.to_datetime(df.date).min()).days),
  'stress_counts': I.stressed.value_counts().sort_index().astype(int).to_dict(),
  'stress_mean': round(float(I.stressed.mean()), 2)}
m = pd.read_csv(DATA_DIR / 'merged_ema_physio.csv')
out['overview']['merged_rows'] = len(m); out['overview']['merged_people'] = int(m.email.nunique())
out['overview']['coverage'] = {k: int(m[[c for c in m if c.startswith(k + '_')]].notna().any(axis=1).sum()) for k in ['sleep', 'hr', 'act', 'spo2']}
cnt = df.email.value_counts(); out['overview']['people_ge30'] = int((cnt >= 30).sum())
out['overview']['rows_ge30'] = int(cnt[cnt >= 30].sum())

sub = ['stressed', 'worried', 'overwhelmed', 'tired', 'sad', 'cheerful', 'content', 'excited']
out['sanity_matrix'] = {'items': sub, 'r': I[sub].corr().round(2).values.tolist()}
out['stress_vs_items'] = I.corr()['stressed'].drop('stressed').round(2).sort_values().to_dict()

I['email'] = df.email.values
keep = cnt[cnt >= 30].index
pp = I[I.email.isin(keep)].groupby('email').stressed.agg(['size', 'mean', 'std'])
pp['id'] = pp.index.str.extract(r'\+(\w+)@')[0].values
out['person_stress'] = pp.sort_values('std').round(2).reset_index(drop=True).to_dict('records')

ov = pd.read_csv(PH / 'corr_overall.csv'); wp = pd.read_csv(PH / 'corr_within_pooled.csv')
ws = pd.read_csv(PH / 'corr_within_person_summary.csv')
f = lambda d: d[(d.target == 'stressed') & d.feature.isin(FEATS)].set_index('feature')
ov, wp, ws = f(ov), f(wp), f(ws)
rows = []
for k in FEATS:
    rows.append({'feature': k, 'label': LABELS[k], 'n': int(ov.loc[k, 'n']), 'r_overall': round(ov.loc[k, 'r'], 3), 'q_overall': round(ov.loc[k, 'q'], 4),
                 'r_pooled': round(wp.loc[k, 'r'], 3), 'q_pooled': round(wp.loc[k, 'q'], 4),
                 'r_person': round(ws.loc[k, 'mean_r'], 3), 'q_person': round(ws.loc[k, 'q'], 4),
                 'pct_pos': ws.loc[k, 'pct_people_r_pos'], 'people': int(ws.loc[k, 'people'])})
out['corr'] = rows
for k in ['act_low_activity_met_minutes_prev', 'hr_median_bpm_prev']:
    o = pd.read_csv(PH / 'corr_overall.csv'); o = o[(o.target == 'stressed') & (o.feature == k)].iloc[0]
    out.setdefault('prev', {})[k] = {'r': round(o.r, 3), 'q': round(o.q, 4)}

lp = pd.read_csv(PH / 'corr_per_person_long.csv'); lp = lp[lp.target == 'stressed']
strip = ['spo2_avg', 'sleep_restfulness', 'sleep_timing', 'act_low_activity_met_minutes', 'sleep_total_sleep', 'hr_avg_bpm']
out['strip'] = {LABELS[k]: lp[lp.feature == k].r.round(3).tolist() for k in strip}

mm = m[m.email.isin(keep)]; pm = mm.groupby('email').mean(numeric_only=True)
out['between'] = {LABELS[k]: round(float(pm[k].corr(pm['stressed'])), 2) for k in strip}
out['between_scatter'] = pm[['spo2_avg', 'stressed']].dropna().round(3).values.tolist()
(ROOT / 'results' / 'deck' / 'deck_data.json').write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: out[k] for k in ['overview', 'stress_vs_items', 'between', 'prev']}, indent=1))
print(pd.DataFrame(rows)[['label', 'r_overall', 'q_overall', 'r_pooled', 'q_pooled', 'r_person', 'q_person', 'pct_pos', 'people']].to_string())
