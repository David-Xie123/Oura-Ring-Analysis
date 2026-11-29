import pandas as pd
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
# Load, format, and aggregate data
df = pd.read_csv(file_path / 'heartrate_2024-10-11_2025-02-28.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['date'] = df['timestamp'].dt.date

def p25(x):
  return x.quantile(0.25)


daily_summary = df.groupby(['email', 'date']).agg(
    avg_bpm=('bpm', 'mean'),
    min_bpm=('bpm', 'min'),
    max_bpm=('bpm', 'max'),
    percentile_25=('bpm', p25),
    median_bpm=("bpm", 'median')
).reset_index()

# Export straight to a fresh CSV file
daily_summary.to_csv(file_path / 'daily_bpm_summary.csv', index=False)