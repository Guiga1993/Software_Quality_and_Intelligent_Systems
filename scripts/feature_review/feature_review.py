"""
02_feature_review.py

PURPOSE
-------
Review the 63 candidate engineering features in:

    generator_health_dataset.csv

before train/test splitting or model training.

The script produces evidence for feature-selection decisions.
It DOES NOT automatically remove features.

TARGET
------
Anomaly State

    0 = Normal      (dataset: pre-anomaly)
    1 = Abnormal    (dataset: anomaly)

METADATA EXCLUDED FROM MODEL FEATURES
-------------------------------------
run_id
scenario
nominal_load
source_file

OUTPUTS
-------
1. feature_review.csv
2. high_correlation_pairs.csv

IMPORTANT
---------
This script does NOT:

- modify generator_health_dataset.csv
- train a model
- perform train/test splitting
- automatically remove features
- use Random Forest feature importance
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_FOLDER.parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "prepare_dataset"
    / "generator_health_dataset.csv"
)

TARGET_COLUMN = "Anomaly State"

METADATA_COLUMNS = [
    "run_id",
    "scenario",
    "nominal_load",
    "source_file",
]

FEATURE_REVIEW_OUTPUT = SCRIPT_FOLDER / "feature_review.csv"

CORRELATION_OUTPUT = SCRIPT_FOLDER / "high_correlation_pairs.csv"


# Screening thresholds.
#
# These thresholds FLAG features for review.
# They DO NOT automatically mean a feature should be removed.

NEAR_CONSTANT_DOMINANCE_THRESHOLD = 95.0

HIGH_CORRELATION_THRESHOLD = 0.95


FEATURE_REVIEW_COLUMN_MEANINGS = {
    "Feature": "The candidate engineering or measurement variable.",
    "Data_Type": "Semantic data type: Numeric, Text, Boolean, or Datetime.",
    "Pandas_Data_Type": "The original pandas dtype, such as float64 or int64.",
    "Missing_Count": "Number of missing values in the feature.",
    "Missing_Percent": "Percentage of observations with missing values.",
    "Unique_Count": "Number of distinct non-missing values.",
    "Constant_Flag": "True when the feature has exactly one unique value.",
    "Dominant_Value": "Most frequently occurring non-missing value.",
    "Dominant_Value_Count": "Number of observations containing the dominant value.",
    "Dominant_Value_Percentage": "Percentage of non-missing observations containing the dominant value.",
    "Near_Constant_Flag": (
        "True when Dominant_Value_Percentage >= "
        f"{NEAR_CONSTANT_DOMINANCE_THRESHOLD:.2f}%. "
        "Threshold variable: NEAR_CONSTANT_DOMINANCE_THRESHOLD."
    ),
    "Min": "Minimum numeric value.",
    "P01": "First percentile; 1% of values are below this value.",
    "Mean": "Arithmetic average of numeric values.",
    "Median": "Middle value after numeric sorting.",
    "P99": "99th percentile; 99% of values are below this value.",
    "Max": "Maximum numeric value.",
    "Std": "Standard deviation, describing numeric variability.",
    "Normal_Mean": "Mean among observations with target value 0.",
    "Abnormal_Mean": "Mean among observations with target value 1.",
    "Normal_Median": "Median among observations with target value 0.",
    "Abnormal_Median": "Median among observations with target value 1.",
    "Median_Difference_Abnormal_Minus_Normal": "Abnormal median minus normal median; descriptive only.",
    "Unique_Count_Percentage": "Unique_Count divided by the number of non-missing observations, multiplied by 100.",
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):
    """Print a readable terminal section."""

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def safe_percent(numerator, denominator):
    """Return a percentage without division-by-zero problems."""

    if denominator == 0:
        return np.nan

    return (numerator / denominator) * 100


def classify_data_type(data_series):
    """Return a simple semantic data type for a pandas Series."""

    if pd.api.types.is_bool_dtype(data_series):
        return "Boolean"

    if pd.api.types.is_numeric_dtype(data_series):
        return "Numeric"

    if pd.api.types.is_datetime64_any_dtype(data_series):
        return "Datetime"

    return "Text"


# ============================================================
# 3. LOAD DATASET
# ============================================================

print_section("FEATURE REVIEW")

if not DATA_FILE.exists():

    print("\nERROR: Could not find:")
    print(DATA_FILE)

    print(
        "\nPlace 02_feature_review.py in the same folder as "
        "generator_health_dataset.csv."
    )

    raise SystemExit


print("\nLoading:")
print(DATA_FILE)


df = pd.read_csv(DATA_FILE)


print(f"\nRows:    {len(df):,}")
print(f"Columns: {len(df.columns):,}")


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

print_section("VALIDATING DATASET STRUCTURE")


required_columns = [
    TARGET_COLUMN,
    *METADATA_COLUMNS,
]


missing_required_columns = [

    column
    for column in required_columns
    if column not in df.columns

]


if missing_required_columns:

    print("\nERROR: Required columns are missing:")

    for column in missing_required_columns:
        print(f"  - {column}")

    raise SystemExit


print("\nRequired columns found.")

print("\nTarget:")
print(f"  {TARGET_COLUMN}")

print("\nMetadata excluded from model features:")

for column in METADATA_COLUMNS:
    print(f"  {column}")


# ============================================================
# 5. DEFINE X AND y
# ============================================================

print_section("DEFINING CANDIDATE FEATURES")


excluded_columns = [
    TARGET_COLUMN,
    *METADATA_COLUMNS,
]


feature_columns = [

    column
    for column in df.columns
    if column not in excluded_columns

]


X = df[feature_columns].copy()

y = df[TARGET_COLUMN].copy()


print(f"\nCandidate engineering features: {len(feature_columns)}")

print(f"Target observations: {len(y):,}")


# ============================================================
# 6. TARGET DISTRIBUTION
# ============================================================

print_section("TARGET DISTRIBUTION")


target_counts = y.value_counts().sort_index()


for target_value, count in target_counts.items():

    percentage = safe_percent(
        count,
        len(y)
    )

    label = (
        "Normal"
        if target_value == 0
        else "Abnormal"
        if target_value == 1
        else "Unknown"
    )

    print(
        f"{target_value} ({label}): "
        f"{count:,} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 7. CHECK DATA TYPES
# ============================================================

print_section("DATA TYPE CHECK")


non_numeric_features = [

    column
    for column in feature_columns
    if not pd.api.types.is_numeric_dtype(X[column])

]


if not non_numeric_features:

    print("\nAll candidate engineering features are numeric.")

else:

    print("\nWARNING: Non-numeric candidate features found:")

    for column in non_numeric_features:
        print(f"  - {column}")


# ============================================================
# 8. FEATURE-BY-FEATURE STATISTICAL REVIEW
# ============================================================

print_section("CALCULATING FEATURE STATISTICS")


review_rows = []


normal_mask = y == 0

abnormal_mask = y == 1


for feature in feature_columns:

    series = X[feature]

    is_numeric = pd.api.types.is_numeric_dtype(series)

    missing_count = series.isna().sum()

    missing_percent = safe_percent(
        missing_count,
        len(series)
    )

    unique_count = series.nunique(dropna=True)

    unique_percent = safe_percent(
        unique_count,
        series.count(),
    )


    # --------------------------------------------------------
    # Basic flags
    # --------------------------------------------------------

    constant_flag = (
        unique_count == 1
    )

    if series.count() == 0:
        dominant_value = np.nan
        dominant_value_count = 0
        dominant_value_percentage = np.nan
        near_constant_flag = False
    else:
        value_counts = series.value_counts(dropna=True)
        dominant_value_count = value_counts.iloc[0]
        dominant_value = value_counts.index[0]
        dominant_value_percentage = safe_percent(
            dominant_value_count,
            series.count(),
        )
        near_constant_flag = (
            dominant_value_percentage >= NEAR_CONSTANT_DOMINANCE_THRESHOLD
        )


    # --------------------------------------------------------
    # Numeric statistics
    # --------------------------------------------------------

    if is_numeric:

        minimum = series.min()

        p01 = series.quantile(0.01)

        mean = series.mean()

        median = series.median()

        p99 = series.quantile(0.99)

        maximum = series.max()

        standard_deviation = series.std()


        normal_series = series[normal_mask]

        abnormal_series = series[abnormal_mask]


        normal_median = normal_series.median()

        abnormal_median = abnormal_series.median()


        normal_mean = normal_series.mean()

        abnormal_mean = abnormal_series.mean()


        # Difference in medians is descriptive only.
        #
        # It is NOT being used as a feature-selection rule.

        median_difference = (
            abnormal_median - normal_median
        )

    else:

        minimum = np.nan
        p01 = np.nan
        mean = np.nan
        median = np.nan
        p99 = np.nan
        maximum = np.nan
        standard_deviation = np.nan

        normal_median = np.nan
        abnormal_median = np.nan

        normal_mean = np.nan
        abnormal_mean = np.nan

        median_difference = np.nan


    review_rows.append({

        "Feature": feature,
        "Data_Type": classify_data_type(series),
        "Pandas_Data_Type": str(series.dtype),
        "Missing_Count": missing_count,
        "Missing_Percent": missing_percent,
        "Unique_Count": unique_count,
        "Unique_Count_Percentage": unique_percent,
        "Constant_Flag": constant_flag,
        "Near_Constant_Flag": near_constant_flag,
        "Dominant_Value": dominant_value,
        "Dominant_Value_Count": dominant_value_count,
        "Dominant_Value_Percentage": dominant_value_percentage,

        "Min": minimum,
        "P01": p01,
        "Mean": mean,
        "Median": median,
        "P99": p99,
        "Max": maximum,
        "Std": standard_deviation,

        "Normal_Mean": normal_mean,
        "Abnormal_Mean": abnormal_mean,
        "Normal_Median": normal_median,
        "Abnormal_Median": abnormal_median,
        "Median_Difference_Abnormal_Minus_Normal": median_difference,

    })


feature_review_df = pd.DataFrame(review_rows)

FEATURE_REVIEW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

feature_review_df.to_csv(
    FEATURE_REVIEW_OUTPUT,
    index=False,
)


FEATURE_REVIEW_DICTIONARY_OUTPUT = (
    SCRIPT_FOLDER / "feature_review_column_dictionary.csv"
)


feature_dictionary_df = pd.DataFrame([
    {
        "Column": column,
        "Meaning": FEATURE_REVIEW_COLUMN_MEANINGS[column],
    }
    for column in feature_review_df.columns
])


FEATURE_REVIEW_DICTIONARY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

feature_dictionary_df.to_csv(
    FEATURE_REVIEW_DICTIONARY_OUTPUT,
    index=False,
)


# ============================================================
# 9. HIGH-CORRELATION PAIR REVIEW
# ============================================================

print_section("CALCULATING FEATURE CORRELATIONS")


numeric_feature_columns = [

    column
    for column in feature_columns

    if pd.api.types.is_numeric_dtype(X[column])

]


correlation_matrix = X[numeric_feature_columns].corr(
    method="pearson"
)


correlation_rows = []


for position, feature_1 in enumerate(numeric_feature_columns):

    for feature_2 in numeric_feature_columns[position + 1:]:

        correlation = correlation_matrix.loc[
            feature_1,
            feature_2,
        ]


        if abs(correlation) >= HIGH_CORRELATION_THRESHOLD:

            correlation_rows.append({

                "Feature_1": feature_1,
                "Feature_2": feature_2,
                "Correlation": correlation,
                "Absolute_Correlation": abs(correlation),

            })


high_correlation_df = pd.DataFrame(correlation_rows)


if not high_correlation_df.empty:

    high_correlation_df = high_correlation_df.sort_values(
        "Absolute_Correlation",
        ascending=False,
    ).reset_index(drop=True)


CORRELATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

high_correlation_df.to_csv(
    CORRELATION_OUTPUT,
    index=False,
)


print(
    f"\nHigh-correlation pairs found: "
    f"{len(high_correlation_df):,}"
)


# ============================================================
# 10. COMPLETION MESSAGE
# ============================================================

print_section("FEATURE REVIEW COMPLETE")

print(f"Reviewed features: {len(feature_review_df):,}")

print(f"Feature review CSV: {FEATURE_REVIEW_OUTPUT}")

print(
    "Feature column dictionary CSV: "
    f"{FEATURE_REVIEW_DICTIONARY_OUTPUT}"
)

print(f"Correlation pairs CSV: {CORRELATION_OUTPUT}")

print("\nThe original dataset was not modified.")

print("\nData-Type Meaning:")
print("  Numeric  = numbers intended for calculations")
print("  Text     = categories or free-form strings")
print("  Boolean  = True/False values")
print("  Datetime = date or timestamp values")
