import pandas as pd
import numpy as np
import ast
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
# df_stress = pd.read_csv(file_path / 'merged_answers.csv')
# df_hrv = pd.read_csv(file_path / 'heartrate_2024-10-11_2025-02-28.csv')
# df_sleep = pd.read_csv(file_path / 'dailysleep_2024-10-11_2025-02-28.csv')
df_activity = pd.read_csv(file_path / 'dailyactivity_2024-10-11_2025-02-28.csv')
# df_steps = pd.read_csv(file_path / 'daily_sleep.csv')
# df_oxygen = pd.read_csv(file_path / 'dailyspo2_2024-10-11_2025-02-28.csv')

# df_activity = df_oxygen.replace('', np.nan).dropna(subset=["spo2_percentage"])

# df_oxygen['avg_spo2_percentage'] = df_oxygen['spo2_percentage'].apply(ast.literal_eval).apply(lambda x: x.get('average') if isinstance(x, dict) else None)

df_activity['date'] = df_activity['day']

df_activity = df_activity[['date', 'active_calories', 'average_met_minutes', 'high_activity_met_minutes', 'low_activity_met_minutes', 'medium_activity_met_minutes', 'email']]

df_activity.to_csv(file_path / "extracted_activity.csv", index=False)