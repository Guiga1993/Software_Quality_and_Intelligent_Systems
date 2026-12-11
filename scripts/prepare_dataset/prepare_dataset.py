"""
Dataset preparation script for the Diesel Generator Health Classification MVP.

Purpose
-------
This script consolidates the labeled experimental runs from the original
Marine Engine Fault dataset into a single CSV file that can later be used
by the machine-learning notebook.

The original dataset contains multiple experimental CSV files representing
different induced abnormal operating conditions and engine loads.

For the first MVP, the classification problem is binary:

    0 = Pre-anomaly / Normal operating condition
    1 = Anomaly / Abnormal operating condition

Important
---------
This script performs DATA PREPARATION only.

It does NOT:
- split data into training and testing sets;
- normalize or standardize features;
- train machine-learning models;
- perform feature scaling;
- perform hyperparameter optimization.

Those operations will be performed later in the machine-learning notebook
using Scikit-Learn pipelines. This separation helps prevent data leakage.
"""

from pathlib import Path

import pandas as pd
import numpy as np


# =====================================================================
# 1. PROJECT PATHS
# =====================================================================

# Path to the root directory of this project.
#
# Expected structure:
#
# Machine_Learning_Project/
# |
# |-- Marine_Engine_Fault_Data_v1/
# |   `-- Marine_Engine_Fault_Data/
# |
# |-- data/
# |-- scripts/
# |   `-- prepare_dataset.py
# |-- notebooks/
# `-- model/
#
# Using pathlib instead of absolute Windows paths makes the script
# easier to reuse on another computer or operating system.

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# Directory containing the original dataset.
#
# IMPORTANT:
# The original dataset should remain unchanged.
# All transformations performed by this script are saved in a new file.

SOURCE_DIR = (
    PROJECT_ROOT/ "Marine_Engine_Fault_Data_v1"/ "Marine_Engine_Fault_Data")

# Output file that will contain the consolidated ML-ready dataset.

OUTPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "prepare_dataset"
    / "generator_health_dataset.csv"
)


# =====================================================================
# 2. EXPERIMENT CONFIGURATION
# =====================================================================

# Each dictionary represents one experimental run.
#
# Additional metadata are defined here because they will later help us:
#
# - understand where every observation came from;
# - analyze results by abnormal-condition type;
# - analyze different operating loads;
# - prevent observations from the same experimental run from being incorrectly distributed between training and testing datasets.
#
# The metadata columns are NOT automatically used as machine-learning input features.

DATASETS = [

    # -----------------------------------------------------------------
    # Air-cooler fouling experiments
    # -----------------------------------------------------------------

    {
        "path": "AC_Fouling/AC_Fouling_40_Load.csv",
        "scenario": "Air Cooler Fouling",
        "load": 40,
    },
    {
        "path": "AC_Fouling/AC_Fouling_60_Load.csv",
        "scenario": "Air Cooler Fouling",
        "load": 60,
    },
    {
        "path": "AC_Fouling/AC_Fouling_75_Load.csv",
        "scenario": "Air Cooler Fouling",
        "load": 75,
    },
    {
        "path": "AC_Fouling/AC_Fouling_85_Load.csv",
        "scenario": "Air Cooler Fouling",
        "load": 85,
    },

    # -----------------------------------------------------------------
    # Compressor air-filter clogging experiments
    # -----------------------------------------------------------------

    {
        "path": "AF_Clogging/AF_Clogging_40_Load.csv",
        "scenario": "Air Filter Clogging",
        "load": 40,
    },
    {
        "path": "AF_Clogging/AF_Clogging_60_Load.csv",
        "scenario": "Air Filter Clogging",
        "load": 60,
    },
    {
        "path": "AF_Clogging/AF_Clogging_75_Load.csv",
        "scenario": "Air Filter Clogging",
        "load": 75,
    },
    {
        "path": "AF_Clogging/AF_Clogging_85_Load.csv",
        "scenario": "Air Filter Clogging",
        "load": 85,
    },

    # -----------------------------------------------------------------
    # Injector-nozzle clogging experiments
    # -----------------------------------------------------------------
    #
    # These experiments use several loads or a load program rather than
    # one fixed nominal load.
    #
    # Therefore, -1 is used here only as metadata to indicate that a
    # single nominal load does not apply. This value will NOT be used as
    # a machine-learning input feature.

    {
        "path": (
            "Injector_Nozzle/"
            "Clogged_Injector_Nozzle1_40_60_85_Load.csv"
        ),
        "scenario": "Injector Nozzle Clogging",
        "load": -1,
    },
    {
        "path": (
            "Injector_Nozzle/"
            "Clogged_Injector_Nozzle2_LoadProgram.csv"
        ),
        "scenario": "Injector Nozzle Clogging",
        "load": -1,
    },

    # -----------------------------------------------------------------
    # Cooling-water pump cavitation experiments
    # -----------------------------------------------------------------

    {
        "path": (
            "Pump_Cavitation/"
            "CW_Pump_Cavitation_60_Load.csv"
        ),
        "scenario": "Cooling Water Pump Cavitation",
        "load": 60,
    },
    {
        "path": (
            "Pump_Cavitation/"
            "CW_Pump_Cavitation_85_Load.csv"
        ),
        "scenario": "Cooling Water Pump Cavitation",
        "load": 85,
    },

    # -----------------------------------------------------------------
    # Turbine degradation experiments
    # -----------------------------------------------------------------

    {
        "path": (
            "Turbine_Degradation/"
            "Turbine_Degradation_40_Load.csv"
        ),
        "scenario": "Turbine Degradation",
        "load": 40,
    },
    {
        "path": (
            "Turbine_Degradation/"
            "Turbine_Degradation_60_Load.csv"
        ),
        "scenario": "Turbine Degradation",
        "load": 60,
    },
    {
        "path": (
            "Turbine_Degradation/"
            "Turbine_Degradation_85_Load.csv"
        ),
        "scenario": "Turbine Degradation",
        "load": 85,
    },
]


# =====================================================================
# 3. COLUMNS REMOVED DURING DATA PREPARATION
# =====================================================================

# These variables were identified during the initial dataset validation
# as unsuitable for the first version of the MVP.
#
# Reasons for removal are documented below.

COLUMNS_TO_DROP = [

    # -----------------------------------------------------------------
    # Time variables
    # -----------------------------------------------------------------
    #
    # These variables identify when an observation occurred during an
    # experiment.
    #
    # They are removed because they could introduce target leakage:
    # instead of learning the physical behavior of the engine, the model
    # could learn approximately when the anomaly was activated during
    # an experimental run.

    "Time_abs",
    "Time_rel",

    # -----------------------------------------------------------------
    # Variables with substantial missing data
    # -----------------------------------------------------------------
    #
    # These measurements were not recorded in multiple experimental
    # runs and therefore contain a large number of missing values.
    #
    # Removing them is more appropriate for the initial MVP than
    # imputing a substantial proportion of artificial values.
    #
    # They are also closely related to specific induced abnormalities,
    # so excluding them reduces potential target-leakage concerns.

    "Compressor Filter Loss",
    "Turbine Back Pressure",

    # -----------------------------------------------------------------
    # Constant variables
    # -----------------------------------------------------------------
    #
    # Initial dataset validation showed that these variables contain no
    # useful variation across the consolidated experimental observations.
    #
    # A constant feature does not provide information that can help a
    # classification algorithm distinguish between classes.

    "Min. In-Cylinder Press. No.1",
    "Min. In-Cylinder Press. No.2",
    "Min. In-Cylinder Press. No.3",
    "Loss with TCH LO",
    "Other Loss",
]


# =====================================================================
# 4. FUNCTION TO LOAD ONE EXPERIMENT
# =====================================================================

def load_experiment(dataset_config, run_id):
    """
    Load and prepare one experimental CSV file.

    Parameters
    ----------
    dataset_config : dict
        Dictionary containing the relative path, scenario description
        and nominal load of the experimental run.

    run_id : str
        Unique identifier assigned to the experimental run.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the measurements together with metadata
        identifying their experimental origin.
    """

    file_path = SOURCE_DIR / dataset_config["path"]

    print(f"Loading: {file_path.name}")

    # Stop execution with a clear error message if an expected source
    # file cannot be found. This makes configuration problems easier to
    # diagnose than allowing the script to fail later.

    if not file_path.exists():
        raise FileNotFoundError(
            f"Source file not found: {file_path}"
        )

    # -----------------------------------------------------------------
    # Reading the original CSV structure
    # -----------------------------------------------------------------
    #
    # The source files contain three header rows:
    #
    # Row 1 -> Full variable name
    # Row 2 -> Abbreviated symbol
    # Row 3 -> Engineering unit
    #
    # For the ML-ready dataset, the full variable name is retained as
    # the column name while the symbol and unit rows are skipped.

    df = pd.read_csv(
        file_path,
        header=0,
        skiprows=[1, 2],
    )

    # -----------------------------------------------------------------
    # Add experiment metadata
    # -----------------------------------------------------------------
    #
    # These fields preserve traceability after the 15 source files are
    # combined.
    #
    # run_id:
    #     Unique identifier for the experimental recording.
    #
    # scenario:
    #     Type of induced abnormal condition.
    #
    # nominal_load:
    #     Nominal engine load during the experiment when applicable.
    #
    # source_file:
    #     Name of the original source CSV.
    #
    # These columns will primarily support analysis and data splitting.
    # They should not automatically be included in X when training the
    # machine-learning models.

    df["run_id"] = run_id
    df["scenario"] = dataset_config["scenario"]
    df["nominal_load"] = dataset_config["load"]
    df["source_file"] = file_path.name

    return df


# =====================================================================
# 5. MAIN DATA PREPARATION PROCESS
# =====================================================================

def main():
    """
    Consolidate all labeled experiments into one ML-ready CSV file.

    The function:
    1. loads each experimental run;
    2. preserves experiment metadata;
    3. concatenates all observations;
    4. removes unsuitable variables;
    5. validates the classification target;
    6. saves the resulting dataset;
    7. displays basic quality-control information.
    """

    dataframes = []

    # -----------------------------------------------------------------
    # Load each experimental run
    # -----------------------------------------------------------------

    for run_number, dataset_config in enumerate(
        DATASETS,
        start=1,
    ):

        # Generate identifiers such as:
        #
        # run_01
        # run_02
        # ...
        # run_15

        run_id = f"run_{run_number:02d}"

        df_run = load_experiment(
            dataset_config=dataset_config,
            run_id=run_id,
        )

        dataframes.append(df_run)

    # -----------------------------------------------------------------
    # Combine all experimental runs
    # -----------------------------------------------------------------
    #
    # ignore_index=True creates a new continuous DataFrame index after
    # the source datasets are combined.

    df = pd.concat(
        dataframes,
        ignore_index=True,
    )

    print("\nRaw combined dataset shape:")
    print(df.shape)

    # -----------------------------------------------------------------
    # Empty-cell check
    # -----------------------------------------------------------------
    # Convert blank strings and whitespace-only strings to NaN. Pandas
    # already interprets many physically empty CSV cells as NaN, but this
    # normalization also handles cells containing spaces or tabs.

    object_columns = df.select_dtypes(include=["object", "string"]).columns

    if len(object_columns) > 0:
        df[object_columns] = df[object_columns].replace(
            r"^\s*$",
            np.nan,
            regex=True,
        )

    empty_rows_before_removal = df.isna().all(axis=1).sum()

    print("\nEmpty rows:")
    if empty_rows_before_removal == 0:
        print("No rows with every cell empty were found.")
    else:
        print(f"Rows with every cell empty: {empty_rows_before_removal:,}")

    # -----------------------------------------------------------------
    # Infinite-value check
    # -----------------------------------------------------------------
    # Positive and negative infinity are invalid numeric measurements.
    # We convert them to NaN so they are treated consistently with
    # missing values throughout the rest of the script.

    numeric_columns = df.select_dtypes(include=np.number).columns

    infinite_counts = df[numeric_columns].apply(
        lambda column: np.isinf(column).sum()
    )

    infinite_counts = infinite_counts[
        infinite_counts > 0
    ].sort_values(ascending=False)

    print("\nInfinite values:")

    if infinite_counts.empty:
        print("No positive or negative infinite values found.")

    else:
        print(infinite_counts)

        df[numeric_columns] = df[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        print("\nInfinite values converted to NaN.")

    # -----------------------------------------------------------------
    # Remove unsuitable features
    # -----------------------------------------------------------------

    df = df.drop(
        columns=COLUMNS_TO_DROP,
        errors="ignore",
    )

    # -----------------------------------------------------------------
    # Remove rows containing missing or invalid numeric values
    # -----------------------------------------------------------------
    # Infinite values were converted to NaN above. Remove complete rows
    # containing NaN after unsuitable columns have been dropped, so only
    # missing values in columns retained for modeling are considered.

    observations_before_missing_removal = len(df)

    df = df.dropna().reset_index(drop=True)

    observations_removed_for_missing_values = (
        observations_before_missing_removal - len(df)
    )

    print("\nMissing/invalid-row removal:")
    print(
        "Observations removed: "
        f"{observations_removed_for_missing_values:,}"
    )
    print(f"Observations remaining: {len(df):,}")

    # -----------------------------------------------------------------
    # Validate target variable
    # -----------------------------------------------------------------
    #
    # The classification target is "Anomaly State".
    #
    # Dataset definition:
    #
    # 0 = Pre-anomaly
    # 1 = Anomaly
    #
    # Within this MVP these will be presented as:
    #
    # 0 = Normal
    # 1 = Abnormal
    #
    # We preserve the original numerical label in the dataset.

    TARGET_COLUMN = "Anomaly State"

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found."
        )

    # Convert the target explicitly to integer.
    #
    # errors="raise" intentionally stops execution if unexpected
    # nonnumeric data are found.

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="raise",
    ).astype(int)

    # Ensure that only the two expected classes exist.

    expected_classes = {0, 1}

    observed_classes = set(
        df[TARGET_COLUMN].unique()
    )

    if not observed_classes.issubset(expected_classes):
        raise ValueError(
            "Unexpected target classes were found: "
            f"{observed_classes}"
        )

    # -----------------------------------------------------------------
    # Basic dataset integrity checks
    # -----------------------------------------------------------------

    if df.empty:
        raise ValueError(
            "The consolidated dataset is empty."
        )

    # Calculate complete-row duplicates.
    # We report them here rather than silently deleting observations,
    # because duplicate handling should always be an explicit decision.

    duplicate_count = df.duplicated().sum()

    # -----------------------------------------------------------------
    # Create the output directory
    # -----------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------------------
    # Save the consolidated dataset
    # -----------------------------------------------------------------
    #
    # index=False prevents the Pandas row index from becoming an
    # unnecessary column in the exported CSV.

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # =================================================================
    # 6. DATA QUALITY SUMMARY
    # =================================================================
    #
    # These outputs are useful for confirming that the preparation
    # process produced the expected dataset.

    print("\n====================================================")
    print("DATASET PREPARATION COMPLETED")
    print("====================================================")

    print(f"\nOutput file:\n{OUTPUT_FILE}")

    print("\nFinal dataset shape:")
    print(df.shape)

    print("\nNumber of observations:")
    print(len(df))

    print("\nNumber of columns:")
    print(len(df.columns))

    # -----------------------------------------------------------------
    # Class distribution
    # -----------------------------------------------------------------

    print("\nClass distribution:")

    class_counts = (
        df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    print(class_counts)

    print("\nClass distribution (%):")

    class_percentages = (
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

    print(class_percentages)

    # -----------------------------------------------------------------
    # Missing values
    # -----------------------------------------------------------------

    missing_values = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    print("\nColumns with missing values:")

    missing_values_only = missing_values[
        missing_values > 0
    ]

    if missing_values_only.empty:
        print("No missing values found.")
    else:
        print(missing_values_only)

    # -----------------------------------------------------------------
    # Duplicate observations
    # -----------------------------------------------------------------

    print("\nCompletely duplicated rows:")
    print(duplicate_count)

    # -----------------------------------------------------------------
    # Observations by experimental run
    # -----------------------------------------------------------------

    print("\nObservations by run:")

    print(
        df["run_id"]
        .value_counts()
        .sort_index()
    )

    # -----------------------------------------------------------------
    # Observations by abnormal-condition scenario
    # -----------------------------------------------------------------

    print("\nObservations by scenario:")

    print(
        df["scenario"]
        .value_counts()
    )

    # -----------------------------------------------------------------
    # Final confirmation
    # -----------------------------------------------------------------

    print("\nDataset successfully saved.")

    print(
        "\nNext step: feature selection and preparation of "
        "the machine-learning notebook."
    )


# =====================================================================
# 7. SCRIPT ENTRY POINT
# =====================================================================
#
# This condition ensures that main() is executed when the file is run
# directly:
#
#     python scripts/prepare_dataset/prepare_dataset.py
#
# but not automatically executed if this file is imported as a module
# by another Python script.

if __name__ == "__main__":
    main()