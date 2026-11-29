import pandas as pd
import numpy as np
import gzip
import csv
import sqlite3
import polars as pl
from functools import reduce
import argparse
from pathlib import Path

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
# 1. Load both files
df_stress = pd.read_csv(file_path / 'extracted_stress.csv').drop_duplicates().dropna(subset=["stress_level"])
df_hrv = pd.read_csv(file_path / 'daily_bpm_summary.csv')
df_sleep = pd.read_csv(file_path / 'extracted_sleep.csv')
df_activity = pd.read_csv(file_path / 'extracted_activity.csv')
# df_steps = pd.read_csv(file_path / 'daily_sleep.csv')
df_oxygen = pd.read_csv(file_path / 'extracted_oxygen.csv')

df_oxygen.loc[df_oxygen["avg_spo2_percentage"] <= 0, "avg_spo2_percentage"] = np.nan
df_oxygen = df_oxygen.groupby(["email", "date"], as_index = False)["avg_spo2_percentage"].mean()

df_sleep = df_sleep.drop(columns="contributors")
df_sleep = df_sleep.groupby(["email", "date"], as_index = False).mean()

data_frames = [df_stress, df_hrv, df_sleep, df_activity, df_oxygen]

shared_column = ["email", "date"]

print("unique number of participants who gave response:", df_stress['email'].nunique())
combined_df = reduce(
    lambda left, right: pd.merge(
        left, right, on=shared_column, how="left"
        ),
        data_frames
        )

# 4. View or save your master dataset
print(combined_df.head())
print("Total survey responses: ", len(combined_df["email"]))
print("Unique number of days: ", combined_df["date"].nunique())
combined_df.to_csv(file_path / 'merged_health_data.csv', index=False)