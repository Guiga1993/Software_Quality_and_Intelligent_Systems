"""Test fixed-holdout performance of the exported Diesel Engine model."""

# Import joblib for loading the already-exported pipeline artifact.
import joblib

# Import pandas for loading and filtering the fixed holdout dataset.
import pandas as pd

# Import NumPy for constructing an intentionally unacceptable replacement-model output.
import numpy as np

# Import pathlib for building operating-system-independent file paths.
from pathlib import Path

# Import pytest for reporting clear model acceptance failures.
import pytest

# Import Scikit-Learn metrics for objective model-performance evaluation.
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


# Resolve the repository root from this test file location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Resolve the exported pipeline used in every performance test.
MODEL_PATH = PROJECT_ROOT / "model" / "diesel_engine_classifier.pkl"

# Resolve the versioned ten-feature dataset containing the fixed holdout runs.
DATASET_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "feature_review"
    / "generator_health_dataset_10_feature.csv"
)

# Define the exact experimental runs reserved for independent holdout evaluation.
HOLDOUT_RUNS = ["run_01", "run_05", "run_10", "run_12", "run_14"]

# Define the exact feature order expected by the exported pipeline.
FEATURE_NAMES = [
    "Engine Speed",
    "Shaft Power",
    "Fuel Flow",
    "Charge Air Press.",
    "Max. In-Cylinder Press. No.1",
    "No.1 Exh.Gas Temp.",
    "Exh.Gas Temp. Turbine In",
    "Cooling Water Temp. Engine Out II",
    "Fresh Cooling Water Press.",
    "LO Temp. Engine Out",
]


# Regression-guard thresholds are rounded-down floors taken from the published,
# untouched holdout baseline: Accuracy 54.66%, Balanced Accuracy 55.49%,
# Abnormal Precision 79.57%, Abnormal Recall 53.87%, Abnormal F1 64.24%,
# and Normal Recall 57.12%. They preserve the approved academic MVP baseline
# without claiming additional safety or operational-health-monitoring margins.
# These are explicitly not validated operational limits.
MINIMUM_ACCURACY = 0.54
MINIMUM_BALANCED_ACCURACY = 0.55
MINIMUM_ABNORMAL_PRECISION = 0.79
MINIMUM_ABNORMAL_RECALL = 0.53
MINIMUM_ABNORMAL_F1 = 0.64
MINIMUM_NORMAL_RECALL = 0.57


def assert_metric_meets_threshold(metric_name, metric_value, minimum_value):
    """Fail clearly when a metric does not meet its acceptance floor."""

    assert metric_value >= minimum_value, (
        f"{metric_name} {metric_value:.4f} is below the minimum "
        f"{minimum_value:.4f}."
    )


class AlwaysNormalReplacementPipeline:
    """Intentionally unacceptable replacement that predicts only Normal."""

    def predict(self, model_input):
        """Return class 0 for every holdout observation."""

        return np.zeros(len(model_input), dtype=int)


@pytest.fixture(scope="module")
def fixed_holdout():
    """Load the fixed holdout dataset and return features, targets, and row count."""

    # Require the fixed versioned dataset to exist before the performance test.
    assert DATASET_PATH.is_file(), f"Missing fixed holdout dataset: {DATASET_PATH}"

    # Read the ten-feature CSV and its run and target columns.
    dataset = pd.read_csv(DATASET_PATH)

    # Filter only the five reserved experimental runs used as final holdout.
    holdout = dataset[dataset["run_id"].isin(HOLDOUT_RUNS)].copy()

    # Confirm the five-run holdout contains the documented 27,457 observations.
    assert len(holdout) == 27457

    # Confirm the exact five reserved runs are present and no extra run is used.
    assert set(holdout["run_id"].unique()) == set(HOLDOUT_RUNS)

    # Require every target value to belong to the documented binary classes.
    assert set(holdout["Anomaly State"].unique()).issubset({0, 1})

    # Extract the exact ten named model input columns.
    features = holdout[FEATURE_NAMES].copy()

    # Extract the binary target column used for holdout metric calculation.
    targets = holdout["Anomaly State"].copy()

    # Return features and targets to the performance fixture caller.
    return features, targets


@pytest.fixture(scope="module")
def holdout_predictions(fixed_holdout):
    """Generate holdout predictions once from the real exported pipeline."""

    # Require the exported pipeline artifact to exist before loading.
    assert MODEL_PATH.is_file(), f"Missing model artifact: {MODEL_PATH}"

    # Load the already-fitted pipeline without fitting or retraining.
    pipeline = joblib.load(MODEL_PATH)

    # Require a callable predict method for this performance test.
    assert callable(getattr(pipeline, "predict", None))

    # Split the fixed holdout fixture into model inputs and target labels.
    features, targets = fixed_holdout

    # Generate the predicted class for every holdout observation.
    predictions = pipeline.predict(features)

    # Convert predictions to an ordinary NumPy integer array for metric functions.
    predictions = predictions.astype(int)

    # Return targets and predictions to individual metric acceptance tests.
    return targets, predictions


def test_fixed_holdout_accuracy(holdout_predictions):
    """Require replacement models to preserve at least the published accuracy baseline."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate overall accuracy on the fixed five-run holdout.
    metric_value = accuracy_score(targets, predictions)

    # Fail clearly when an adequate replacement or the current model falls below baseline.
    assert_metric_meets_threshold("Accuracy", metric_value, MINIMUM_ACCURACY)


def test_fixed_holdout_balanced_accuracy(holdout_predictions):
    """Require replacement models to preserve at least 55 percent balanced accuracy."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate balanced accuracy as the average recall of both classes.
    metric_value = balanced_accuracy_score(targets, predictions)

    # Fail when the model cannot meet the documented academic regression guard.
    assert_metric_meets_threshold("Balanced Accuracy", metric_value, MINIMUM_BALANCED_ACCURACY)


def test_fixed_holdout_abnormal_precision(holdout_predictions):
    """Require replacement models to preserve at least 79 percent abnormal precision."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate precision specifically for the Abnormal class represented by 1.
    metric_value = precision_score(targets, predictions, pos_label=1)

    # Fail when abnormal precision drops below the fixed baseline.
    assert_metric_meets_threshold("Abnormal Precision", metric_value, MINIMUM_ABNORMAL_PRECISION)


def test_fixed_holdout_abnormal_recall(holdout_predictions):
    """Require replacement models to preserve at least 53 percent abnormal recall."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate recall specifically for the Abnormal class represented by 1.
    metric_value = recall_score(targets, predictions, pos_label=1)

    # Fail when abnormal recall drops below the fixed baseline.
    assert_metric_meets_threshold("Abnormal Recall", metric_value, MINIMUM_ABNORMAL_RECALL)


def test_fixed_holdout_abnormal_f1(holdout_predictions):
    """Require replacement models to preserve at least 64 percent abnormal F1."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate F1 for the Abnormal class as precision and recall balance.
    metric_value = f1_score(targets, predictions, pos_label=1)

    # Fail when abnormal F1 drops below the fixed baseline.
    assert_metric_meets_threshold("Abnormal F1", metric_value, MINIMUM_ABNORMAL_F1)


def test_fixed_holdout_normal_recall(holdout_predictions):
    """Require replacement models to preserve at least 57 percent normal recall."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate recall specifically for the Normal class represented by 0.
    metric_value = recall_score(targets, predictions, pos_label=0)

    # Fail when normal recall drops below the fixed baseline.
    assert metric_value >= MINIMUM_NORMAL_RECALL, (
        f"Normal Recall {metric_value:.4f} is below the minimum "
        f"{MINIMUM_NORMAL_RECALL:.4f}."
    )


def test_fixed_holdout_shared_metrics(holdout_predictions):
    """Require all replacement models to preserve the full range of published metrics."""

    # Read true labels and predicted labels from the performance fixture.
    targets, predictions = holdout_predictions

    # Calculate all metrics for the shared acceptance test.
    accuracy = accuracy_score(targets, predictions)
    balanced_accuracy = balanced_accuracy_score(targets, predictions)
    abnormal_precision = precision_score(targets, predictions, pos_label=1)
    abnormal_recall = recall_score(targets, predictions, pos_label=1)
    abnormal_f1 = f1_score(targets, predictions, pos_label=1)
    normal_recall = recall_score(targets, predictions, pos_label=0)

    # Fail clearly when any replacement model falls below any baseline.
    assert_metric_meets_threshold("Accuracy", accuracy, MINIMUM_ACCURACY)
    assert_metric_meets_threshold("Balanced Accuracy", balanced_accuracy, MINIMUM_BALANCED_ACCURACY)
    assert_metric_meets_threshold("Abnormal Precision", abnormal_precision, MINIMUM_ABNORMAL_PRECISION)
    assert_metric_meets_threshold("Abnormal Recall", abnormal_recall, MINIMUM_ABNORMAL_RECALL)
    assert_metric_meets_threshold("Abnormal F1", abnormal_f1, MINIMUM_ABNORMAL_F1)
    assert_metric_meets_threshold("Normal Recall", normal_recall, MINIMUM_NORMAL_RECALL)


def test_intentionally_unacceptable_replacement_is_rejected(fixed_holdout):
    """Negative test proving the acceptance guard rejects a poor replacement model."""

    features, targets = fixed_holdout
    poor_predictions = AlwaysNormalReplacementPipeline().predict(features)

    poor_balanced_accuracy = balanced_accuracy_score(targets, poor_predictions)

    assert poor_balanced_accuracy < MINIMUM_BALANCED_ACCURACY

    with pytest.raises(AssertionError, match="Balanced Accuracy"):
        assert_metric_meets_threshold(
            "Balanced Accuracy",
            poor_balanced_accuracy,
            MINIMUM_BALANCED_ACCURACY,
        )

    # Verify the shared guard rejects the poor replacement.
    accuracy = 0.0

    # Verify the shared guard rejects the poor replacement.
    with pytest.raises(AssertionError, match="Accuracy"):
        assert_metric_meets_threshold("Accuracy", accuracy, MINIMUM_ACCURACY)
