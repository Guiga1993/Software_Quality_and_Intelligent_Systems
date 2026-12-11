# Validate Reference Data Script

## Purpose

`validate_reference_data.py` compares `Reference_Data.csv` against the 15 labeled engine-fault scenario files.

Its purpose is to help determine whether the reference baseline is suitable for representing normal operating conditions in the machine-learning project.

The script does not:

- Change either the reference or scenario files
- Create Normal/Abnormal labels
- Train a machine-learning model
- Decide definitively whether the reference dataset is valid

It collects evidence for a manual review.

## How to Run

From the project root:

```powershell
python scripts/validate_reference_data/validate_reference_data.py
```

The virtual environment may also be activated first:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/validate_reference_data/validate_reference_data.py
```

## Inputs

The script reads:

```text
Marine_Engine_Fault_Data_v1/Marine_Engine_Fault_Data/Reference_Data.csv
```

It then reads scenario CSV files from these five folders:

- `AC_Fouling`
- `AF_Clogging`
- `Injector_Nozzle`
- `Pump_Cavitation`
- `Turbine_Degradation`

Both reference and scenario files use the dataset's three-row header convention. The script keeps the full variable-name row and skips the symbol and unit rows.

It does not include `dataset_index.csv` or `variable_dictionary.csv` in the comparison.

## Analysis Performed

The script reports:

- Dataset row and column counts
- Missing values
- Shared and incompatible columns
- Common numeric variables
- Numeric descriptive summaries
- Range overlap for each common numeric variable
- Potential operating-condition warnings when range overlap is below 50%

Range overlap is a screening metric, not a definitive validity test.

## Outputs

The script creates three CSV files in:

```text
outputs/validate_reference_data/
```

### `reference_numeric_summary.csv`

Contains descriptive statistics for numeric variables in `Reference_Data.csv`, including:

- Count
- Mean
- Standard deviation
- Minimum
- 5th percentile
- Median
- 95th percentile
- Maximum

Use this file to understand the baseline reference operating range.

### `scenario_numeric_summary.csv`

Contains the same descriptive statistics for all 15 combined scenario datasets.

Use this file to compare the overall range and distribution of measurements in abnormal scenarios with the reference baseline.

### `reference_scenario_overlap.csv`

Contains one row per common numeric variable and reports:

- Variable name
- Reference minimum and maximum
- Scenario minimum and maximum
- Range-overlap percentage

This is the primary report to review. Variables with low overlap, especially load, speed, torque, power, fuel measurements, temperatures, and pressures, may indicate operating-condition differences rather than actual health differences.

The script also prints low-overlap warnings in the terminal.

## Important Interpretation

A large difference between reference and scenario data may mean the reference is a poor representation of normal conditions under matched operating states. A high range overlap does not prove validity, and a low overlap does not automatically invalidate the reference; the result requires domain and modeling review.
