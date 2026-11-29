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
df_stress = pd.read_csv(file_path / 'merged_answers.csv')
# df_hrv = pd.read_csv(file_path / 'heartrate_2024-10-11_2025-02-28.csv')
# df_sleep = pd.read_csv(file_path / 'dailysleep_2024-10-11_2025-02-28.csv')
# df_activity = pd.read_csv(file_path / 'dailyactivity_2024-10-11_2025-02-28.csv')
# df_steps = pd.read_csv(file_path / 'daily_sleep.csv')
# df_oxygen = pd.read_csv(file_path / 'dailyspo2_2024-10-11_2025-02-28.csv')

# df_stress['answer_value'] = df_stress['answer_value'].split(',')

df_stress['health_level'] = df_stress['answer_value'].str.split(',').str[0]
df_stress['content_level'] = df_stress['answer_value'].str.split(',').str[1]
df_stress['tired_level'] = df_stress['answer_value'].str.split(',').str[2]
df_stress['overwhelmed_level'] = df_stress['answer_value'].str.split(',').str[3]
df_stress['cheerful_level'] = df_stress['answer_value'].str.split(',').str[4]
df_stress['loneliness_level'] = df_stress['answer_value'].str.split(',').str[5]
df_stress['sadness_level'] = df_stress['answer_value'].str.split(',').str[6]
df_stress['angriness_level'] = df_stress['answer_value'].str.split(',').str[7]
df_stress['excitedness_level'] = df_stress['answer_value'].str.split(',').str[8]
df_stress['worried_level'] = df_stress['answer_value'].str.split(',').str[9]
df_stress['stress_level'] = df_stress['answer_value'].str.split(',').str[10]
df_stress['safety_level'] = df_stress['answer_value'].str.split(',').str[11]

df_stress = df_stress.drop(columns=['answer_value'])

df_stress.to_csv(file_path / "extracted_stress.csv", index=False)