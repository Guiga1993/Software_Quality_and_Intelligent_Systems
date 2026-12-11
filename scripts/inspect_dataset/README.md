# Inspect Dataset Script

## Purpose

`inspect_dataset.py` performs an initial quality and structure inspection of the original Marine Engine Fault CSV files. It is a read-only analysis: it does not modify or remove source data.

The script searches every experimental scenario file, reads each file using the dataset's three-row header format, and creates a consolidated text report.

## How to Run

From the project root:

```powershell
python scripts/inspect_dataset/inspect_dataset.py
```

The virtual environment may also be activated first:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/inspect_dataset/inspect_dataset.py
```

## Inputs

The script reads scenario files from:

```text
Marine_Engine_Fault_Data_v1/Marine_Engine_Fault_Data/
```

It searches recursively and excludes:

- `Reference_Data.csv`
- `dataset_index.csv`
- `variable_dictionary.csv`

## Analysis Performed

For every scenario file, the report includes:

- Row and column counts
- Missing-value counts and percentages
- `Anomaly State` class distribution
- Duplicate observations
- Constant variables

A combined dataset summary also reports:

- Total observations and columns
- Global target distribution
- Global missing values
- Constant variables
- Duplicate observations
- Load distribution
- Scenario distribution
- Source file distribution

## Output

The script creates:

```text
outputs/inspect_dataset/dataset_inspection_report.txt
```

### `dataset_inspection_report.txt`

This text report is the human-readable record of the initial data inspection. Use it to understand dataset quality and to identify data-cleaning decisions before modeling.

It does not contain data rows. It contains counts and summaries intended for review.
