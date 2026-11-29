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
# df_stress = pd.read_csv(file_path / 'merged_answers.csv')
# df_hrv = pd.read_csv(file_path / 'heartrate_2024-10-11_2025-02-28.csv')
df_sleep = pd.read_csv(file_path / 'dailysleep_2024-10-11_2025-02-28.csv')
df_sleep2 = pd.read_csv(file_path / "sleep_2024-10-11_2025-02-28.csv")
# df_activity = pd.read_csv(file_path / 'dailyactivity_2024-10-11_2025-02-28.csv')
# df_steps = pd.read_csv(file_path / 'daily_sleep.csv')
# df_oxygen = pd.read_csv(file_path / 'dailyspo2_2024-10-11_2025-02-28.csv')

# df_stress['answer_value'] = df_stress['answer_value'].split(',')

df_sleep = pd.merge(df_sleep, df_sleep2, on=["day", "email"], how='inner')

df_sleep['date'] = df_sleep['day']

df_sleep = df_sleep.filter(items=['date', 'email', 'score', 'average_hrv', 'deep_sleep_duration', 'contributors', 'rem_sleep_duration', 'lowest_heart_rate', 'average_breath'])

df_sleep.to_csv(file_path / "extracted_sleep.csv", index=False)