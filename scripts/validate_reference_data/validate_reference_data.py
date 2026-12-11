"""
validate_reference_data.py

PURPOSE
-------
This script performs an initial validation of Reference_Data.csv against
the scenario CSV files.

The main question is:

    Can Reference_Data.csv reasonably represent the NORMAL operating state?

Before using Reference_Data.csv as the Normal class in a machine-learning
classifier, we need to make sure the model would not simply learn differences
in operating conditions.

Example of a problem:

    Reference data: mostly low engine load
    Scenario data:  mostly high engine load

A classifier could then learn:

    low load  -> Normal
    high load -> Abnormal

instead of learning actual engine health.

IMPORTANT
---------
This script DOES NOT:
    - Train a machine-learning model
    - Modify the original CSV files
    - Assign Normal/Abnormal labels
    - Delete columns

It only INSPECTS and COMPARES the datasets.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the project and dataset folders from the script location.
# This avoids depending on a hard-coded Windows path.
SCRIPT_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_FOLDER.parent.parent

DATA_FOLDER = (
    PROJECT_ROOT
    / "Marine_Engine_Fault_Data_v1"
    / "Marine_Engine_Fault_Data"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "outputs"
    / "validate_reference_data"
)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Exact name of the reference file.
REFERENCE_FILENAME = "Reference_Data.csv"

# Scenario folders included in this validation.
SCENARIO_FOLDERS = (
    "AC_Fouling",
    "AF_Clogging",
    "Injector_Nozzle",
    "Pump_Cavitation",
    "Turbine_Degradation",
)

# Name of the anomaly-state column used in scenario files.
ANOMALY_COLUMN = "Anomaly State"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):
    """
    Prints a visual separator so the terminal output is easier to read.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def load_csv(file_path):
    """
    Loads a CSV file using pandas.

    If loading fails, the script prints the reason and returns None
    instead of immediately crashing.
    """

    try:
        dataframe = pd.read_csv(
            file_path,
            header=0,
            skiprows=[1, 2],
            encoding="utf-8",
        )
        return dataframe

    except Exception as error:
        print(f"\nERROR loading {file_path.name}:")
        print(error)
        return None


def summarize_dataset(name, dataframe):
    """
    Prints basic information about one dataset.

    This includes:
        - Number of rows
        - Number of columns
        - Duplicate rows
        - Total missing values
    """

    print(f"\nDataset: {name}")
    print("-" * 60)

    print(f"Rows:              {len(dataframe):,}")
    print(f"Columns:           {len(dataframe.columns):,}")
    print(f"Duplicate rows:    {dataframe.duplicated().sum():,}")
    print(f"Missing values:    {dataframe.isna().sum().sum():,}")

    if ANOMALY_COLUMN in dataframe.columns:

        print(f"{ANOMALY_COLUMN} present: YES")

        print("\nAnomaly State distribution:")

        print(
            dataframe[ANOMALY_COLUMN]
            .value_counts(dropna=False)
            .sort_index()
        )

    else:

        print(f"{ANOMALY_COLUMN} present: NO")


def get_numeric_summary(dataframe):
    """
    Produces useful statistics for numeric columns.

    We intentionally calculate more than just min/max because outliers
    can make min/max misleading.

    Statistics:
        Count
        Mean
        Standard deviation
        Minimum
        5th percentile
        Median
        95th percentile
        Maximum
    """

    numeric_df = dataframe.select_dtypes(include=np.number)

    if numeric_df.empty:
        return pd.DataFrame()

    summary = pd.DataFrame(index=numeric_df.columns)

    summary["Count"] = numeric_df.count()
    summary["Mean"] = numeric_df.mean()
    summary["Std"] = numeric_df.std()
    summary["Min"] = numeric_df.min()
    summary["P05"] = numeric_df.quantile(0.05)
    summary["Median"] = numeric_df.median()
    summary["P95"] = numeric_df.quantile(0.95)
    summary["Max"] = numeric_df.max()

    return summary


def calculate_range_overlap(reference_series, scenario_series):
    """
    Calculates basic overlap between two numeric ranges.

    Example:

        Reference:
            25% to 75% load

        Scenario:
            50% to 100% load

        Overlapping region:
            50% to 75%

    This function returns an overlap ratio between 0 and 1.

        0   = no range overlap
        1   = complete overlap

    IMPORTANT:
    This is only a screening metric.

    Range overlap alone does NOT prove that two distributions are the same.
    """

    reference_series = reference_series.dropna()
    scenario_series = scenario_series.dropna()

    if reference_series.empty or scenario_series.empty:
        return np.nan

    reference_min = reference_series.min()
    reference_max = reference_series.max()

    scenario_min = scenario_series.min()
    scenario_max = scenario_series.max()

    combined_min = min(reference_min, scenario_min)
    combined_max = max(reference_max, scenario_max)

    overlap_start = max(reference_min, scenario_min)
    overlap_end = min(reference_max, scenario_max)

    total_range = combined_max - combined_min

    # Both datasets contain the exact same constant value.
    if total_range == 0:
        return 1.0

    overlap = max(0, overlap_end - overlap_start)

    return overlap / total_range


# ============================================================
# 3. FIND THE CSV FILES
# ============================================================

print_section("REFERENCE DATA VALIDATION")

print(f"\nData folder:")
print(DATA_FOLDER)


reference_path = DATA_FOLDER / REFERENCE_FILENAME


if not reference_path.exists():

    print(f"\nERROR: {REFERENCE_FILENAME} was not found.")

    print(
        "\nMake sure Reference_Data.csv is located in the same "
        "folder as this script, or change DATA_FOLDER."
    )

    input("\nPress Enter to exit...")
    raise SystemExit


# Find the scenario CSV files only in the five experiment folders.
scenario_files = []

for folder_name in SCENARIO_FOLDERS:

    folder_path = DATA_FOLDER / folder_name

    if not folder_path.is_dir():
        print(f"\nWARNING: Scenario folder not found: {folder_path}")
        continue

    scenario_files.extend(sorted(folder_path.glob("*.csv")))


scenario_files = sorted(scenario_files, key=lambda path: str(path).lower())


if not scenario_files:

    print("\nERROR: No scenario CSV files were found in the configured folders.")

    input("\nPress Enter to exit...")
    raise SystemExit


print(f"\nReference file:")
print(f"  {REFERENCE_FILENAME}")

print(f"\nScenario files found: {len(scenario_files)}")

for file in scenario_files:
    print(f"  - {file.name}")


# ============================================================
# 4. LOAD REFERENCE DATA
# ============================================================

print_section("LOADING REFERENCE DATA")


reference_df = load_csv(reference_path)


if reference_df is None:

    input("\nPress Enter to exit...")
    raise SystemExit


summarize_dataset(
    REFERENCE_FILENAME,
    reference_df
)


# ============================================================
# 5. LOAD SCENARIO DATA
# ============================================================

print_section("LOADING SCENARIO DATA")


scenario_dataframes = []


for file in scenario_files:

    dataframe = load_csv(file)

    if dataframe is None:
        continue

    summarize_dataset(
        file.name,
        dataframe
    )

    # Add the original filename.
    #
    # This is ONLY for validation and traceability.
    # It should NOT become a machine-learning feature later.
    dataframe = dataframe.copy()

    dataframe["_Source_File"] = file.name

    scenario_dataframes.append(dataframe)


if not scenario_dataframes:

    print("\nERROR: No scenario datasets could be loaded.")

    input("\nPress Enter to exit...")
    raise SystemExit


# Combine all scenario datasets temporarily.
scenario_df = pd.concat(
    scenario_dataframes,
    ignore_index=True,
    sort=False
)


print("\nCombined scenario dataset:")

print(f"Rows:    {len(scenario_df):,}")
print(f"Columns: {len(scenario_df.columns):,}")


# ============================================================
# 6. COMPARE COLUMNS
# ============================================================

print_section("COLUMN COMPARISON")


reference_columns = set(reference_df.columns)

scenario_columns = set(scenario_df.columns)


# _Source_File was created by us.
scenario_columns.discard("_Source_File")


common_columns = sorted(
    reference_columns.intersection(scenario_columns)
)


reference_only_columns = sorted(
    reference_columns - scenario_columns
)


scenario_only_columns = sorted(
    scenario_columns - reference_columns
)


print(f"\nCommon columns: {len(common_columns)}")

for column in common_columns:
    print(f"  {column}")


print(f"\nColumns only in Reference_Data.csv: "
      f"{len(reference_only_columns)}")

for column in reference_only_columns:
    print(f"  {column}")


print(f"\nColumns only in scenario data: "
      f"{len(scenario_only_columns)}")

for column in scenario_only_columns:
    print(f"  {column}")


# ============================================================
# 7. CHECK MISSING VALUES
# ============================================================

print_section("MISSING VALUE CHECK")


reference_missing = (
    reference_df
    .isna()
    .sum()
)


reference_missing = reference_missing[
    reference_missing > 0
]


print("\nReference_Data.csv:")

if reference_missing.empty:

    print("No missing values found.")

else:

    print(reference_missing)


scenario_missing = (
    scenario_df
    .drop(columns=["_Source_File"], errors="ignore")
    .isna()
    .sum()
)


scenario_missing = scenario_missing[
    scenario_missing > 0
]


print("\nCombined scenario data:")

if scenario_missing.empty:

    print("No missing values found.")

else:

    print(scenario_missing)


# ============================================================
# 8. IDENTIFY COMMON NUMERIC VARIABLES
# ============================================================

print_section("COMMON NUMERIC VARIABLES")


reference_numeric = set(
    reference_df
    .select_dtypes(include=np.number)
    .columns
)


scenario_numeric = set(
    scenario_df
    .select_dtypes(include=np.number)
    .columns
)


common_numeric_columns = sorted(
    reference_numeric.intersection(scenario_numeric)
)


# Anomaly State is a target/label, not an engine measurement.
if ANOMALY_COLUMN in common_numeric_columns:
    common_numeric_columns.remove(ANOMALY_COLUMN)


print(
    f"\nCommon numeric variables found: "
    f"{len(common_numeric_columns)}"
)


for column in common_numeric_columns:
    print(f"  {column}")


# ============================================================
# 9. NUMERIC SUMMARY
# ============================================================

print_section("NUMERIC SUMMARY")


reference_summary = get_numeric_summary(
    reference_df[common_numeric_columns]
)


scenario_summary = get_numeric_summary(
    scenario_df[common_numeric_columns]
)


print("\nReference_Data.csv numeric summary:\n")

if reference_summary.empty:

    print("No common numeric variables available.")

else:

    print(reference_summary.round(3).to_string())


print("\nScenario data numeric summary:\n")

if scenario_summary.empty:

    print("No common numeric variables available.")

else:

    print(scenario_summary.round(3).to_string())


# ============================================================
# 10. RANGE OVERLAP CHECK
# ============================================================

print_section("REFERENCE VS SCENARIO RANGE OVERLAP")


overlap_results = []


for column in common_numeric_columns:

    overlap = calculate_range_overlap(
        reference_df[column],
        scenario_df[column]
    )

    reference_min = reference_df[column].min()
    reference_max = reference_df[column].max()

    scenario_min = scenario_df[column].min()
    scenario_max = scenario_df[column].max()


    overlap_results.append({

        "Variable": column,

        "Reference_Min": reference_min,

        "Reference_Max": reference_max,

        "Scenario_Min": scenario_min,

        "Scenario_Max": scenario_max,

        "Range_Overlap": overlap
    })


overlap_df = pd.DataFrame(overlap_results)


if not overlap_df.empty:

    # Lowest overlap first because these variables deserve
    # our attention first.

    overlap_df = overlap_df.sort_values(
        "Range_Overlap"
    )


    print("\nLowest-overlap variables appear first.\n")


    display_overlap = overlap_df.copy()

    display_overlap["Range_Overlap_%"] = (
        display_overlap["Range_Overlap"] * 100
    )


    columns_to_show = [

        "Variable",

        "Reference_Min",

        "Reference_Max",

        "Scenario_Min",

        "Scenario_Max",

        "Range_Overlap_%"
    ]


    print(
        display_overlap[columns_to_show]
        .round(2)
        .to_string(index=False)
    )


# ============================================================
# 11. IDENTIFY POTENTIAL WARNING VARIABLES
# ============================================================

print_section("POTENTIAL OPERATING-CONDITION WARNINGS")


# This threshold is only a screening threshold.
#
# It does NOT mean that <50% automatically makes the dataset invalid.
# It simply tells us which variables deserve manual investigation.

LOW_OVERLAP_THRESHOLD = 0.50


if overlap_df.empty:

    print("\nNo overlap comparison could be performed.")


else:

    low_overlap = overlap_df[
        overlap_df["Range_Overlap"] < LOW_OVERLAP_THRESHOLD
    ]


    if low_overlap.empty:

        print(
            "\nNo common numeric variables had less than "
            "50% range overlap."
        )

        print(
            "\nThis is encouraging, but it does NOT yet prove "
            "that Reference_Data.csv is a valid Normal class."
        )


    else:

        print(
            "\nWARNING: The following variables have less than "
            "50% range overlap:"
        )

        for _, row in low_overlap.iterrows():

            print(
                f"  {row['Variable']}: "
                f"{row['Range_Overlap'] * 100:.1f}%"
            )


        print(
            "\nThese variables should be inspected carefully."
        )

        print(
            "A classifier might use operating-condition differences "
            "instead of actual engine-health differences."
        )


# ============================================================
# 12. SAVE REPORTS
# ============================================================

print_section("SAVING VALIDATION REPORTS")


# These reports are saved in the validate_reference_data output folder.
#
# They do NOT modify any original dataset.


reference_summary_path = (
    OUTPUT_FOLDER / "reference_numeric_summary.csv"
)


scenario_summary_path = (
    OUTPUT_FOLDER / "scenario_numeric_summary.csv"
)


overlap_report_path = (
    OUTPUT_FOLDER / "reference_scenario_overlap.csv"
)


reference_summary.to_csv(
    reference_summary_path
)


scenario_summary.to_csv(
    scenario_summary_path
)


overlap_df.to_csv(
    overlap_report_path,
    index=False
)


print("\nCreated:")

print(f"  {reference_summary_path}")
print(f"  {scenario_summary_path}")
print(f"  {overlap_report_path}")


# ============================================================
# 13. FINAL MESSAGE
# ============================================================

print_section("INITIAL VALIDATION COMPLETE")


print(
    """
The script has NOT decided whether Reference_Data.csv is Normal.

It has only collected the evidence needed for that decision.

NEXT STEP:

Review reference_scenario_overlap.csv.

We are especially interested in operating-condition variables such as:

    - Engine speed
    - Engine load
    - Torque
    - Power
    - Fuel-related measurements
    - Temperatures
    - Pressures

Large differences between Reference and Scenario operating conditions
may indicate that a machine-learning model could learn the experiment
conditions rather than engine health.

Do NOT create the Normal/Abnormal target variable yet.
"""
)


# Keeps the terminal open when the script is started by double-clicking.
input("Press Enter to exit...")