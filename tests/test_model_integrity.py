"""Test the integrity of the exported Diesel Engine Classification model."""

# Import JSON for reading the model metadata and verifying its documented contract.
import json

# Import the joblib library for loading the already-exported Scikit-Learn pipeline.
import joblib

# Import NumPy for finite-number and repeated-prediction checks.
import numpy as np

# Import pandas for constructing and inspecting one-row model input DataFrames.
import pandas as pd

# Import pytest to report integrity failures as clear test results.
import pytest


# Resolve the repository root from this test file location.
PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent

# Resolve the required serialized pipeline artifact.
MODEL_PATH = PROJECT_ROOT / "model" / "diesel_engine_classifier.pkl"

# Resolve the required metadata JSON artifact.
METADATA_PATH = PROJECT_ROOT / "model" / "diesel_engine_classifier_metadata.json"


@pytest.fixture(scope="module")
def loaded_model():
    """Load the exported pipeline once for all integrity tests."""

    # Require the serialized pipeline to exist before attempting deserialization.
    assert MODEL_PATH.is_file(), f"Missing model artifact: {MODEL_PATH}"

    # Load the already-fitted pipeline without fitting or retraining it.
    model = joblib.load(MODEL_PATH)

    # Require a callable prediction method before any integrity test uses it.
    assert callable(getattr(model, "predict", None)), "Model does not provide predict()."

    # Return the loaded pipeline to the integrity tests.
    return model


@pytest.fixture(scope="module")
def metadata():
    """Load and return the exported model metadata JSON."""

    # Require metadata to exist because it defines the model input contract.
    assert METADATA_PATH.is_file(), f"Missing metadata artifact: {METADATA_PATH}"

    # Read the JSON using UTF-8 so engineering symbols are handled correctly.
    with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
        return json.load(metadata_file)


def test_model_artifacts_load(loaded_model, metadata):
    """Confirm that the real pipeline and metadata artifacts can be loaded."""

    # A loaded pipeline must expose the predict method confirmed by the fixture.
    assert callable(loaded_model.predict)

    # Metadata must identify the intended binary classification problem.
    assert metadata["problem_type"] == "Binary Classification"


def test_metadata_accepts_exact_ten_features(metadata):
    """Confirm metadata defines exactly ten unique named input features."""

    # Read the exact feature list from the exported JSON artifact.
    feature_names = metadata["feature_names"]

    # The MVP contract requires exactly ten input measurements.
    assert len(feature_names) == 10

    # Duplicate feature names would make the model input ambiguous.
    assert len(set(feature_names)) == 10

    # Metadata must also state that ten features are expected.
    assert metadata["number_of_features"] == 10


def test_real_pipeline_accepts_named_dataframe(loaded_model, metadata):
    """Confirm the real pipeline accepts one row containing the ten named features."""

    # Read the exact order published in the metadata artifact.
    feature_names = metadata["feature_names"]

    # Create a finite, neutral software-check row for one prediction call.
    sample_values = [float(index + 1) for index in range(len(feature_names))]

    # Build the one-row DataFrame with exact metadata names and order.
    model_input = pd.DataFrame([sample_values], columns=feature_names)

    # Reject non-finite input values before calling the exported pipeline.
    assert np.isfinite(model_input.to_numpy()).all()

    # Call the real already-fitted pipeline without fitting or retraining.
    predicted = loaded_model.predict(model_input)

    # One input row must produce exactly one predicted class.
    assert len(predicted) == 1


def test_class_labels_are_binary(metadata):
    """Confirm the exported metadata defines only Normal and Abnormal classes."""

    # Read the documented label mapping from metadata.
    class_labels = metadata["class_labels"]

    # JSON keys may be strings, but their labels must be exactly these values.
    assert set(class_labels.values()) == {"Normal", "Abnormal"}

    # The Normal and Abnormal labels must correspond to classes 0 and 1.
    assert class_labels["0"] == "Normal"

    # The second documented label must correspond to class 1.
    assert class_labels["1"] == "Abnormal"


def test_predictions_are_reproducible(loaded_model, metadata):
    """Confirm repeated predictions on the same input produce identical classes."""

    # Read the exact feature names from exported metadata.
    feature_names = metadata["feature_names"]

    # Create a finite one-row DataFrame for repeated real predictions.
    model_input = pd.DataFrame(
        [[float(index + 1) for index in range(len(feature_names))]],
        columns=feature_names,
    )

    # Generate the first real prediction from the already-fitted pipeline.
    first_prediction = loaded_model.predict(model_input)

    # Generate the second real prediction using the identical input.
    second_prediction = loaded_model.predict(model_input)

    # NumPy array equality verifies that every repeated class is identical.
    assert np.array_equal(first_prediction, second_prediction)

    # A binary classifier must return only class 0 or class 1.
    assert set(first_prediction).issubset({0, 1})
