
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path

# --------------------------------------------------
# 1. Load your dataset
# --------------------------------------------------

parser = argparse.ArgumentParser(description="Read a data file path.")

# Add the path argument
parser.add_argument(
    "data_path", 
    type=str, 
    help="The path to your input data file (e.g., path/to/data.csv)"
)

args = parser.parse_args()

# read in data path from command line
file_path = Path(args.data_path)

# Replace with your actual dataset filename
df = pd.read_csv(file_path / "merged_health_data.csv")

# --------------------------------------------------
# 2. Define variables and plot titles
# --------------------------------------------------

variables = {
    # "age": "Age (yrs)",
    "average_breath": "Avg. Breathing Rate (breaths/min)",
    "average_hrv": "Average HRV (ms)",
    # "body_temp_contributor_score": "Body Temperature Contributor Score",
    "deep_sleep_duration": "Deep Sleep (mins)",
    "min_bpm": "Lowest HR (bpm)",
    # "recovery_index": "Recovery Index",
    "rem_sleep_duration": "REM Sleep (mins)",
    # "step_count": "Step Count"
}

# --------------------------------------------------
# 3. Set plot appearance
# --------------------------------------------------

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    nrows=3,
    ncols=3,
    figsize=(15, 10)
)

axes = axes.flatten()

# --------------------------------------------------
# 4. Generate KDE plots
# --------------------------------------------------

for i, (column, title) in enumerate(variables.items()):

    ax = axes[i]

    # Remove missing and infinite values
    data = df[column].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    # Plot kernel density distribution
    sns.kdeplot(
        data=data,
        ax=ax,
        fill=True,
        color="#72A6CC",
        edgecolor="black",
        linewidth=1.2,
        alpha=0.8,
        bw_adjust=1,
        cut=0
    )

    # Individual subplot formatting
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("Density" if i % 3 == 0 else "")

    ax.tick_params(axis="both", labelsize=8)

    # Light gridlines
    ax.grid(
        True,
        linestyle="-",
        alpha=0.25
    )

# --------------------------------------------------
# 5. Overall figure formatting
# --------------------------------------------------

fig.suptitle(
    "Distributions of Continuous Variables",
    fontsize=16,
    y=0.99
)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)

# --------------------------------------------------
# 6. Save and display figure
# --------------------------------------------------

plt.savefig(
    "continuous_variable_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()