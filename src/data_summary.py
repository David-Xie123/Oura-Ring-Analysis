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

df = pd.read_csv(file_path / "merged_health_data.csv").drop_duplicates().dropna(subset="email")

description = df.describe()
print(description)
print(df.info())
print("Value counts for emails: \n", df["email"].value_counts())
print("Unique emails: ", df["email"].nunique())
counts_df = df["email"].value_counts().reset_index()
print("Emails with >= 30 responses: ", len(counts_df[counts_df["count"] >= 30]))
print("Value counts for date: \n", df["date"].value_counts())
print("Unique date: ", df["date"].nunique())

# df["date"].hist()
# plt.show()

emotion_columns = ["health_level", "content_level", "tired_level", "overwhelmed_level",
                   "cheerful_level", "loneliness_level", "sadness_level", "angriness_level",
                   "excitedness_level", "worried_level", "stress_level", "safety_level"]

emotion_matrix = df[emotion_columns].corr(numeric_only = True)
print("Emotion correlation matrix (raw): ", emotion_matrix)

NEGATIVE = ["tired_level", "overwhelmed_level", "loneliness_level", "sadness_level", "worried_level", "angriness_level", "stress_level"]

def to_flip(answers):
    flipped = answers.copy()
    flipped[NEGATIVE] = 6 - flipped[NEGATIVE]
    return flipped

flip_df = to_flip(df)

# Five positive-affect items that need reverse-coding
positive_items = [
    "health_level", "content_level", "cheerful_level", "excitedness_level", "safety_level"
]

# Replace these example response labels with the exact
# five response options used in your questionnaire.
response_levels = [
    1, 2, 3, 4, 5
]

# Assign scores to responses
negative_scoring = {
    response: score
    for score, response in enumerate(response_levels)
}

positive_scoring = {
    response: 4 - score
    for score, response in enumerate(response_levels)
}

# Create a copy of the original dataset
df = df.copy()

# Score each questionnaire item
for item in emotion_columns:
    if item in positive_items:
        df[item + "_score"] = df[item].map(positive_scoring)
    else:
        df[item + "_score"] = df[item].map(negative_scoring)

# Sum all 12 items to create the composite distress score
score_columns = [item + "_score" for item in emotion_columns]

# Require all 12 responses to be present
df["composite_distress_score"] = (
    df[score_columns].sum(axis=1, min_count=12)
)

# Display results
print(df[score_columns + ["composite_distress_score"]].head())

# Verify the score range
print("Minimum score:", df["composite_distress_score"].min())
print("Maximum score:", df["composite_distress_score"].max())


emotion_matrix = flip_df[emotion_columns].corr(numeric_only = True)
print("Emotion correlation matrix (flipped): ", emotion_matrix)

print("Mean stress level: ", flip_df["stress_level"].mean())

std_by_email = flip_df.groupby("email")["stress_level"].std().reset_index().sort_values(by="stress_level")
print("Standard deviation for stress_level by person: ", std_by_email)

counts = flip_df["stress_level"].value_counts().sort_index()
ax = counts.plot(kind = "bar", edgecolor = "black")
ax.bar_label(ax.containers[0], padding = 3)

plt.savefig(file_path / "stress_bar_chart.png")
# plt.show()

# Save to CSV file
df.to_csv(file_path / "composite_distress_score.csv")