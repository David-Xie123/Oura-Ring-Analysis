import pandas as pd
import numpy as np
import gc
import argparse
import gzip
import polars as pl
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import pingouin as pg

parser = argparse.ArgumentParser(description="Read a data file path.")

# Add the path argument
parser.add_argument(
    "data_path", 
    type=str, 
    help="The path to your input data file (e.g., path/to/data.csv)"
)

# Reverse-coded negative emotions
NEGATIVE = ["tired_level", "overwhelmed_level", "loneliness_level", "sadness_level", "worried_level", "angriness_level", "stress_level"]

def to_flip(answers):
    flipped = answers.copy()
    flipped[NEGATIVE] = 6 - flipped[NEGATIVE]
    return flipped

# Parse the arguments
args = parser.parse_args()

# read in data path from command line
file_path = Path(args.data_path)

# 1. Define the exact columns you want to extract
target_col = ["stress_level", "overwhelmed_level"]
feature_cols = [
    "avg_bpm", "min_bpm", "max_bpm", "percentile_25", "median_bpm",
    "score",
    "active_calories", "medium_activity_met_minutes", "average_met_minutes", "high_activity_met_minutes", "low_activity_met_minutes",
    "avg_spo2_percentage"
]
all_needed_cols = target_col + feature_cols

df = pd.read_csv(file_path / "merged_health_data.csv")

# 3. Handle missing data (NaN) 
# First, drop rows that don't even have a target stress score logged
df_clean = df.dropna(subset=target_col).copy()
# df_clean = df_clean1.dropna(subset=['avg_bpm']).copy()

df_clean = to_flip(df_clean)
# remove testing accounts
excluded_emails = ["grp-smiles+000@hs.uci.edu", "grp-smiles+128@hs.uci.edu"]
df_clean = df_clean[~df_clean["email"].isin(excluded_emails)]
print("Number of total emails in df_clean: ", len(df_clean))
# Fill missing feature gaps with the mean average of that specific column
# for col in feature_cols:
#    if df_clean[col].isnull().any():
#        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())

# 4. Separate features (X) and target (y)
X = df_clean[feature_cols]
y = df_clean[target_col]

# 5. SCALE THE FEATURES (Crucial for comparing active percentages vs oxygen levels)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# 6. Calculate the correlation of X against y
# Calculate correlation of all features in X against the target y
correlations = X_scaled.corrwith(y['stress_level'])

print("\nCorrelations between stress and variables:")
print(correlations)

corr_df = correlations.to_frame(name='correlation_with_stress')

# Save to CSV
corr_df.to_csv(file_path / 'stress_correlations.csv', index_label='variable')

# New variable
correlations = X_scaled.corrwith(y['overwhelmed_level'])

print("\nCorrelations between overwhelmed and variables:")
print(correlations)

corr_df = correlations.to_frame(name='correlation_with_overwhelmed')

corr_df.to_csv(file_path / 'overwhelmed_correlations.csv', index_label='variable')

# Print results
print("Correlation between avg_bpm and (sleep) score: ",
      X_scaled['avg_bpm'].corr(X_scaled['score']))

print("Correlation between avg_bpm and avg_spo2_percentage: ",
       X_scaled['avg_bpm'].corr(X_scaled['avg_spo2_percentage']))

data = {
    "Variable Pair": [
        "avg_bpm vs score",
        "avg_bpm vs avg_spo2_percentage"
    ],
    "Correlation": [
        X_scaled['avg_bpm'].corr(X_scaled['score']),
        X_scaled['avg_bpm'].corr(X_scaled['avg_spo2_percentage'])
    ]
}

df_combined = X_scaled.copy()
df_combined['stress_level'] = y['stress_level']

# Compute pairwise correlations specifically against 'stress_level'
results = pg.pairwise_corr(df_combined, columns=['stress_level'])
# print("Available columns:", results.columns.tolist())

# Filter results so you only see anxiety vs all other X_scaled features
# It automatically provides columns 'CI95%' as a list [lower, upper]
df_results = results[['X', 'Y', 'r', 'n', 'CI95', 'p_unc']]
df_results = df_results.rename(columns={"X":"target", "Y":"feature", "p_unc":"p-value"})
print(df_results)

df_results.to_csv(file_path / "corr_overall.csv")

# New variable
df_combined = X_scaled.copy()
df_combined['overwhelmed_level'] = y['overwhelmed_level']

print("Average BPM: ", df_clean['avg_bpm'])

results = pg.pairwise_corr(df_combined, columns=['overwhelmed_level'])
# print("Available columns:", results.columns.tolist())

# Filter results so you only see anxiety vs all other X_scaled features
# It automatically provides columns 'CI95%' as a list [lower, upper]
print(results[['X', 'Y', 'r', 'n', 'CI95', 'p_unc']])

print("Total number of participants: ", len(np.unique(df['email'])))

# Convert to DataFrame and save to CSV
df_corr = pd.DataFrame(data)
df_corr.to_csv(file_path / "bpm_correlations.csv", index=False)

# between person corr
df_combined = X
df_combined['stress_level'] = y['stress_level']

# print(len(df_clean['email']),len(df_combined['overwhelmed_level']))
df_combined["email"] = df_clean["email"]
email_counts = df_combined["email"].value_counts()
df_person = df_combined.groupby("email", as_index = False).mean()
print(df_person)
frequent_emails = email_counts[email_counts >= 30].index
# df_person["email"] = df_clean["email"]
filtered_df = df_person[df_person["email"].isin(frequent_emails)]

results = pg.pairwise_corr(filtered_df, columns=['stress_level'])
print(results[['X', 'Y', 'r', 'n', 'CI95', 'p_unc']])

filtered_df.plot.scatter(x="avg_spo2_percentage", y="stress_level", c="orange", s=100)
plt.xlabel("Average SpO2 (%)")
plt.ylabel("Average Stress (1-5)")
plt.xlim(96, 99.5)
plt.ylim(1, 5)
plt.savefig(file_path / "stress_per_person_chart.png", dpi=300, bbox_inches="tight")
# plt.title("Each dot = one student: average SpO2 vs average stress (r = +0.35)")
plt.show()