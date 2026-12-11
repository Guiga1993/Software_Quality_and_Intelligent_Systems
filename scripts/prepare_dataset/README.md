# Prepare Dataset Script

## Purpose

`prepare_dataset.py` consolidates the 15 experimental fault scenario CSV files into one machine-learning-ready dataset.

The script:

- Loads all AC fouling, AF clogging, injector-nozzle, pump-cavitation, and turbine-degradation experiments.
- Reads the full variable-name header while skipping the symbol and unit header rows.
- Adds traceability metadata to every observation.
- Removes variables identified as unsuitable for the initial MVP.
- Converts the target to integer format.
- Saves one consolidated CSV file.

It does not split data, train a model, scale values, or perform feature selection.

## How to Run

From the project root:

```powershell
python scripts/prepare_dataset/prepare_dataset.py
```

The virtual environment may also be activated first:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/prepare_dataset/prepare_dataset.py
```

## Inputs

The script reads 15 scenario files from:

```text
Marine_Engine_Fault_Data_v1/Marine_Engine_Fault_Data/
```

It uses only:

- 4 AC fouling files
- 4 AF clogging files
- 2 injector-nozzle files
- 2 pump-cavitation files
- 3 turbine-degradation files

It does not include `Reference_Data.csv` in the consolidated ML dataset.

## Metadata Added

Each observation receives:

| Column | Purpose |
|---|---|
| `run_id` | Identifies the experimental run, such as `run_01` through `run_15`. |
| `scenario` | Describes the induced abnormal condition. |
| `nominal_load` | Records the nominal load; `-1` indicates that no single nominal load applies. |
| `source_file` | Records the original scenario CSV file. |

## Target Column

`Anomaly State` is the classification target:

- `0` = Pre-anomaly / Normal
- `1` = Anomaly / Abnormal

Metadata columns should be used for traceability and grouping, not automatically as machine-learning features.

## Variables Removed

The first MVP currently removes:

- `Time_abs` and `Time_rel`, to reduce experimental time-related leakage.
- `Compressor Filter Loss` and `Turbine Back Pressure`, due to substantial missing measurements.
- `Min. In-Cylinder Press. No.1`, `No.2`, and `No.3`, because they contain no variation.
- `Loss with TCH LO` and `Other Loss`, because they contain no variation.

## Output

The script creates:

```text
outputs/prepare_dataset/generator_health_dataset.csv
```

### `generator_health_dataset.csv`

This is the consolidated, ML-ready dataset intended for exploratory analysis and later modeling.

It contains:

- Sensor and derived engine measurements
- The `Anomaly State` target
- Run, scenario, load, and source-file metadata
- The unwanted columns listed above removed

The original source CSV files remain unchanged.

## Data Validation

The script validates and reports several dataset-quality conditions:

- Detects and reports positive or negative infinite values in numeric columns.
- Converts `inf` and `-inf` values to `NaN`.
- Removes complete rows containing `NaN` after unsuitable columns are removed.
- Reports the number of observations removed for missing or invalid values.
- Counts completely duplicated observations without removing them.
- Verifies that `Anomaly State` is numeric and contains only `0` and `1`.
- Stops with an error if the source file or consolidated dataset is missing or empty.
- Converts blank and whitespace-only cells to `NaN`.
- Detects and reports rows whose every cell is empty.

Missing and infinite values are removed from the consolidated CSV; they are not converted to zero or imputed.
