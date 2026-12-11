"""
Initial data-quality inspection for the Marine Engine Fault dataset.

Purpose
-------
This script analyzes the original experimental CSV files before any
preprocessing decisions are made.

The objective is to identify:

- number of observations per file;
- number of columns;
- missing values;
- percentage of missing values;
- target-class distribution;
- duplicated observations;
- variables with no variation.

IMPORTANT:
This script does NOT modify the original dataset.
"""

from pathlib import Path

# Provides access to operating-system information such as the terminal output stream.
import sys

# pandas is used to read CSV files and calculate dataset statistics.
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# __file__ is the path to this Python script.
# parent gets the scripts/ directory, and parent.parent gets the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Define the report location for this script and create its output directory.
OUTPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "inspect_dataset"
    / "dataset_inspection_report.txt"
)
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


class ReportWriter:
    """Send print() output to both the terminal and a text file."""

    def __init__(self, terminal, report_file):
        # terminal is the original screen output, while report_file receives saved text.
        self.terminal = terminal
        self.report_file = report_file

    def write(self, message):
        # Write every printed piece of text to both destinations.
        self.terminal.write(message)
        self.report_file.write(message)

    def flush(self):
        # Make sure both destinations receive text immediately instead of delaying it.
        self.terminal.flush()
        self.report_file.flush()


# Open the report in write mode ("w") so an older report is replaced each time.
report_file = OUTPUT_FILE.open("w", encoding="utf-8")

# Keep the original output stream so it can be restored when the inspection finishes.
original_stdout = sys.stdout

# Redirect print() statements through ReportWriter for this script.
sys.stdout = ReportWriter(original_stdout, report_file)


# Build the complete path to the folder containing the original experimental CSV files.
SOURCE_DIR = (
    PROJECT_ROOT
    / "Marine_Engine_Fault_Data_v1"
    / "Marine_Engine_Fault_Data"
)


# ============================================================
# 2. IDENTIFY THE EXPERIMENTAL CSV FILES
# ============================================================

# rglob("*.csv") searches the source folder recursively, including subfolders.
csv_files = list(SOURCE_DIR.rglob("*.csv"))

# These files describe the dataset or contain reference information rather than
# individual labeled engine-fault experiments, so they are excluded below.
excluded_files = {
    "Reference_Data.csv",
    "dataset_index.csv",
    "variable_dictionary.csv",
}

# Keep only CSV files whose file names are not in excluded_files.
scenario_files = [
    file
    for file in csv_files
    if file.name not in excluded_files
]


# ============================================================
# 3. BASIC DATASET INFORMATION
# ============================================================

print("=" * 60)
print("MARINE ENGINE FAULT DATASET - INITIAL INSPECTION")
print("=" * 60)

print(f"\nNumber of scenario files found: {len(scenario_files)}")


# Store every experimental DataFrame here so that they can
# later be combined for dataset-level analysis.

dataframes = []


# ============================================================
# 4. INSPECT EACH EXPERIMENTAL FILE
# ============================================================

for file_path in sorted(scenario_files):

    print("\n" + "-" * 60)
    print(f"FILE: {file_path.name}")
    print("-" * 60)

    # The original files contain three header rows:
    #
    # Row 1 = full variable name
    # Row 2 = abbreviated variable symbol
    # Row 3 = engineering unit
    #
    # We retain row 1 as the column names and skip rows 2 and 3.

    df = pd.read_csv(
        file_path,
        header=0,
        skiprows=[1, 2],
    )

    print(f"Rows:    {len(df)}")
    print(f"Columns: {len(df.columns)}")

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_count = df.isna().sum()

    missing_percentage = (
        df.isna()
        .mean()
        .mul(100)
        .round(2)
    )

    missing_summary = pd.DataFrame(
        {
            "Missing Values": missing_count,
            "Missing (%)": missing_percentage,
        }
    )

    missing_summary = missing_summary[
        missing_summary["Missing Values"] > 0
    ]

    print("\nMissing values:")

    if missing_summary.empty:
        print("No missing values found.")
    else:
        print(missing_summary)

    # --------------------------------------------------------
    # Target distribution
    # --------------------------------------------------------

    if "Anomaly State" in df.columns:

        print("\nAnomaly State distribution:")

        print(
            df["Anomaly State"]
            .value_counts(dropna=False)
            .sort_index()
        )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    duplicate_count = df.duplicated().sum()

    print(f"\nDuplicated rows: {duplicate_count}")

    # Preserve source-file information for later analysis.

    df["source_file"] = file_path.name

    dataframes.append(df)


# ============================================================
# 5. COMBINE THE DATA FOR GLOBAL ANALYSIS
# ============================================================

combined_df = pd.concat(
    dataframes,
    ignore_index=True,
)

print("\n")
print("=" * 60)
print("COMPLETE DATASET SUMMARY")
print("=" * 60)

print(f"\nTotal observations: {len(combined_df)}")
print(f"Total columns:      {len(combined_df.columns)}")


# ============================================================
# 6. GLOBAL TARGET DISTRIBUTION
# ============================================================

print("\n--- Target distribution ---")

target_counts = (
    combined_df["Anomaly State"]
    .value_counts()
    .sort_index()
)

target_percentage = (
    combined_df["Anomaly State"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

target_summary = pd.DataFrame(
    {
        "Observations": target_counts,
        "Percentage (%)": target_percentage,
    }
)

print(target_summary)


# ============================================================
# 7. GLOBAL MISSING-VALUE ANALYSIS
# ============================================================

print("\n--- Missing-value analysis ---")

missing_count = combined_df.isna().sum()

missing_percentage = (
    combined_df.isna()
    .mean()
    .mul(100)
    .round(2)
)

missing_summary = pd.DataFrame(
    {
        "Missing Values": missing_count,
        "Missing (%)": missing_percentage,
    }
)

missing_summary = (
    missing_summary[
        missing_summary["Missing Values"] > 0
    ]
    .sort_values(
        "Missing (%)",
        ascending=False,
    )
)

if missing_summary.empty:
    print("No missing values found.")
else:
    print(missing_summary)


# ============================================================
# 8. IDENTIFY CONSTANT VARIABLES
# ============================================================

print("\n--- Constant variables ---")

# Metadata and target columns are not considered when looking
# for constant sensor variables.

columns_to_ignore = {
    "Anomaly State",
    "source_file",
}

constant_columns = []

for column in combined_df.columns:

    if column in columns_to_ignore:
        continue

    # nunique() determines the number of unique values.
    # dropna=True prevents missing values from being counted
    # as an additional unique measurement.

    unique_values = combined_df[column].nunique(
        dropna=True
    )

    if unique_values <= 1:
        constant_columns.append(column)


if constant_columns:

    for column in constant_columns:
        print(f"- {column}")

else:
    print("No constant variables found.")


# ============================================================
# 9. DUPLICATE ANALYSIS
# ============================================================

print("\n--- Duplicate observations ---")

# source_file is removed from this particular calculation,
# because it is metadata added by this inspection script.

duplicate_check = combined_df.drop(
    columns=["source_file"]
)

duplicate_count = duplicate_check.duplicated().sum()

print(
    f"Completely duplicated observations: "
    f"{duplicate_count}"
)


# ============================================================
# 10. FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 60)
print("INITIAL DATA INSPECTION COMPLETED")
print("=" * 60)

print(
    "\nNo data were modified or removed during this analysis."
)

print(
    "The results should be reviewed before defining the "
    "preprocessing strategy."
)

sys.stdout = original_stdout
report_file.close()
print(f"Inspection report saved to: {OUTPUT_FILE}")