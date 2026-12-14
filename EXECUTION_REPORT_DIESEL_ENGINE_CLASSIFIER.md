# Diesel Engine Classifier — Notebook Execution Report

**Execution date:** 2026-12-13  
**Notebook:** `notebooks/Diesel_Engine_Classifier.ipynb`  
**Environment:** Python 3.13.0, VS Code Jupyter kernel  
**Execution mode:** Code cells executed sequentially in notebook order; Markdown cells skipped

## 1. Executive Summary

The notebook executed successfully from imports through model export and reload verification. All 20 code cells were executed, and no code-cell failure occurred.

The public GitHub RAW dataset link was accessible. The prepared CSV loaded successfully and contained 89,468 observations and 15 columns.

The selected final model was an optimized Support Vector Machine (SVM). It achieved 54.66% overall accuracy and 55.49% balanced accuracy on the untouched holdout dataset. Reloading the exported model produced 100% prediction agreement and unchanged balanced accuracy.

## 2. Dataset and GitHub Accessibility

### Dataset URL

`https://raw.githubusercontent.com/Guiga1993/Software_Quality_and_Intelligent_Systems/main/data/generator_health_dataset_10_features.csv`

### Dataset Validation

- Observations: 89,468
- Columns: 15
- Missing values: 0 across all columns
- Duplicate rows: 0
- Numerical features: 10
- Target: `Anomaly State`
- Metadata: `run_id`, `scenario`, `nominal_load`, `source_file`
- Normal observations: 26,591 (29.72%)
- Abnormal observations: 62,877 (70.28%)
- Majority-class baseline accuracy: 70.28%

The GitHub repository and RAW file path are accessible from this environment.

## 3. Data Quality and Holdout Setup

The initial data inspection passed:

- No missing values
- No duplicate observations
- Data types were consistent
- The 10 selected model features were present
- Two experimental runs contained only abnormal observations: `run_09` and `run_10`

A run-level holdout split was used:

- Training observations: 62,011 (69.31%)
- Holdout observations: 27,457 (30.69%)
- Training runs: 10
- Holdout runs: 5
- No run appeared in both the training and holdout datasets
- Both target classes were represented in training and holdout data
- All observations were accounted for

## 4. Cross-Validation and Model Tuning

Five-fold GroupKFold cross-validation was configured using experimental runs. No training run was reused inside a validation fold.

### Optimized cross-validation results

| Model | Mean Accuracy | Mean Balanced Accuracy |
|---|---:|---:|
| Decision Tree | 53.81% | 58.58% |
| SVM | 56.98% | 58.14% |
| KNN | 55.33% | 50.84% |
| Gaussian Naive Bayes | 56.74% | 50.62% |

### Tuning highlights

- **KNN:** 21 neighbors and uniform weights; mean balanced accuracy 50.84%
- **Decision Tree:** depth 10, minimum leaf size 20, no class weighting; mean balanced accuracy 58.58%
- **Gaussian Naive Bayes:** variance smoothing 1e-9; mean balanced accuracy 50.62%
- **SVM:** RBF kernel, C=1.0, gamma=scale; mean balanced accuracy 58.14%

The notebook identified the Decision Tree as the highest-ranked model during consolidated cross-validation, while it selected the SVM as the final exported model.

## 5. Final Holdout Evaluation

The final model was fitted from the training data and evaluated only on the held-out experimental runs.

- Holdout observations: 27,457
- Accuracy: 54.66%
- Balanced accuracy: 55.49%
- Abnormal precision: 79.57%
- Abnormal recall: 53.87%
- Abnormal F1-score: 64.24%
- Normal recall: 57.12%
- Difference versus SVM cross-validation: -2.65 percentage points

### Confusion matrix

|  | Predicted Normal | Predicted Abnormal |
|---|---:|---:|
| Actual Normal | TN 3,825 | FP 2,871 |
| Actual Abnormal | FN 9,578 | TP 11,183 |

The final holdout result indicates only moderate generalization. In particular, the model missed 9,578 abnormal observations.

## 6. Scenario-Level Results

| Scenario | Observations | Accuracy | Balanced Accuracy | Abnormal Recall |
|---|---:|---:|---:|---:|
| Air Cooler Fouling | 4,678 | 53.78% | 68.76% | 37.51% |
| Air Filter Clogging | 4,820 | 39.90% | 52.86% | 9.46% |
| Cooling Water Pump Cavitation | 6,263 | 17.85% | 33.00% | 2.93% |
| Injector Nozzle Clogging | 6,791 | 99.84% | Not applicable: single class | 99.84% |
| Turbine Degradation | 4,905 | 54.45% | 50.00% | 100.00% |

Scenario coverage was complete. Balanced accuracy could not be calculated for Injector Nozzle Clogging because it was a single-class holdout scenario.

## 7. Export and Integrity Verification

The following files were exported during notebook execution:

- `notebooks/diesel_engine_classifier.pkl` — model size 2.41 MB
- `notebooks/diesel_engine_classifier_metadata.json` — metadata size 1,687 bytes

Reload verification passed:

- Exported model file found
- Metadata file found
- SVM pipeline reloaded successfully
- StandardScaler and SVM structure verified
- All 10 feature names matched
- Engineering units and class labels verified
- Original/reloaded predictions matched for all 27,457 holdout observations
- Prediction agreement: 100%
- Reloaded balanced accuracy remained 55.49%

## 8. Executed Code-Cell Log

| Execution | Cell ID | Stage | Status |
|---:|---|---|---|
| 1 | `#VSC-fe11d4c6` | Import Python libraries | Passed |
| 2 | `#VSC-7d2693f8` | Load dataset from GitHub | Passed |
| 3 | `#VSC-08564c90` | Inspect dataset | Passed |
| 4 | `#VSC-a05aec73` | Target class distribution | Passed |
| 5 | `#VSC-b00f2114` | Feature distributions | Passed |
| 6 | `#VSC-cf568d68` | Correlation and class comparison | Passed |
| 7 | `#VSC-47b62886` | Experimental run analysis | Passed |
| 8 | `#VSC-94f68588` | Holdout split and integrity checks | Passed |
| 9 | `#VSC-d6e5c3ff` | Configure classification pipelines | Passed |
| 10 | `#VSC-b7c1fa5c` | Configure and validate GroupKFold | Passed |
| 11 | `#VSC-07c30f5d` | Initial model cross-validation | Passed |
| 12 | `#VSC-2ece66c2` | KNN tuning | Passed |
| 13 | `#VSC-5b3440ac` | Decision Tree tuning | Passed |
| 14 | `#VSC-40853cf5` | Gaussian Naive Bayes tuning | Passed |
| 15 | `#VSC-ba540699` | SVM tuning | Passed |
| 16 | `#VSC-387492d2` | Optimized model comparison | Passed |
| 17 | `#VSC-21b10e19` | Final holdout evaluation | Passed |
| 18 | `#VSC-bde269bb` | Scenario-level analysis | Passed |
| 19 | `#VSC-aa9133a7` | Export model and metadata | Passed |
| 20 | `#VSC-ebda6f10` | Reload and integrity verification | Passed |

## 9. Conclusion

The execution validates the notebook workflow and confirms that the GitHub RAW dataset URL is usable in Colab and VS Code. The dataset is complete and the run-level holdout strategy prevents experimental-run overlap.

The exported SVM artifact is technically consistent and reproducible: it reloads correctly and reproduces all tested predictions. However, its 55.49% holdout balanced accuracy indicates that the current MVP classifier has limited predictive performance and should not be treated as production-ready without further data, feature, and modeling improvements.
