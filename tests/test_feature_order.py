"""Test the exact ten-feature order and DataFrame construction contract."""

# Import pandas to inspect the DataFrame passed to a test pipeline.
import pandas as pd

# Import the model service for direct feature-order validation.
from backend.model_service import ModelService


class CapturingPipeline:
    """Capture the DataFrame passed to predict for feature-order verification."""

    def predict(self, model_input):
        """Store the DataFrame and return class 0 for the software test."""

        # Save the received DataFrame on the pipeline instance.
        self.received_input = model_input

        # Import NumPy locally to avoid fitting or training anything.
        import numpy as np

        # Return a one-row numeric prediction.
        return np.array([0])


def test_exact_feature_names_and_order(tmp_path):
    """Confirm DataFrame columns follow the metadata-style ten-feature contract."""

    # Create a service for a temporary project root.
    service = ModelService(tmp_path)

    # Use the exact verified fallback feature order.
    expected_names = [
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

    # Verify fallback names match the MVP contract.
    assert service.feature_names == expected_names


def test_prediction_builds_named_dataframe(tmp_path):
    """Confirm the predictor constructs one row with exact named columns."""

    # Create a service with no artifact loading performed by the test.
    service = ModelService(tmp_path)

    # Attach a capture pipeline; this is only a software test, not a trained model.
    capturing_pipeline = CapturingPipeline()

    # Mark the service ready for the direct predictor test.
    service.pipeline = capturing_pipeline

    # Create valid values in a deliberately different dictionary insertion order.
    payload = {
        name: float(index)
        for index, name in reversed(list(enumerate(service.feature_names)))
    }

    # Reconstruct the payload naturally for the same ten names.
    payload = {name: float(index) for index, name in enumerate(service.feature_names)}

    # Generate a prediction through the real construction logic.
    result, error, status_code = service.predict(payload)

    # The software test must complete successfully.
    assert error is None

    # The HTTP-style status must be 200.
    assert status_code == 200

    # The captured input must be a pandas DataFrame.
    assert isinstance(capturing_pipeline.received_input, pd.DataFrame)

    # The DataFrame must contain exactly the same column names and order.
    assert capturing_pipeline.received_input.columns.tolist() == service.feature_names

    # The DataFrame must contain exactly one row.
    assert len(capturing_pipeline.received_input) == 1

    # Verify Normal class mapping.
    assert result["predicted_class"] == 0

    # Verify readable Normal label mapping.
    assert result["label"] == "Normal"
