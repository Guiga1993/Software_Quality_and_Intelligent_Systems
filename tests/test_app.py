"""Test API validation and response behavior without retraining the exported model."""

# Import NumPy so tests can use the same one-dimensional prediction shape.
import numpy as np

# Import pytest for parameterized tests and fixtures.
import pytest

# Import the application and service package for test setup.
from backend.app import app, model_service


class DummyPipeline:
    """Provide a software-only prediction stub for label-mapping tests."""

    def __init__(self, result):
        """Store the class that the stub should return."""

        # Save a numeric 0 or 1 for each test instance.
        self.result = result

    def predict(self, model_input):
        """Return one prediction corresponding to the first DataFrame row."""

        # Return the NumPy shape normally produced by a Scikit-Learn classifier.
        return np.array([self.result])


@pytest.fixture
def client():
    """Create a fresh Flask test client for each test."""

    # Enable testing mode so request failures produce clear exceptions.
    app.config.update(TESTING=True)

    # Return a client that submits requests without a real network server.
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """Create one complete measurement object for prediction tests."""

    # Supply finite placeholder measurements; no operating limits are applied.
    return {name: float(index + 1) for index, name in enumerate(model_service.feature_names)}


def test_frontend_is_served(client):
    """Confirm that the existing frontend folder contains the application page."""

    # Request the root page through the Flask static route.
    response = client.get("/")

    # The successful page response must contain the experimental warning.
    assert response.status_code == 200

    # The warning text must be visible in the delivered HTML.
    assert b"Experimental use only" in response.data


def test_health_reports_missing_artifacts(client):
    """Confirm startup reports not-ready when exported artifacts are absent."""

    # Skip this assertion only when a real model was supplied for verification.
    if model_service.is_ready():
        pytest.skip("The exported model is present, so missing-artifact behavior is not expected.")

    # Request the readiness endpoint.
    response = client.get("/api/health")

    # Missing artifacts must produce a structured service-unavailable response.
    assert response.status_code == 503

    # The JSON body must state that the model is not ready.
    assert response.get_json()["model_ready"] is False


def test_metadata_endpoint_returns_feature_contract(client):
    """Confirm that feature names and the warning are available from the API."""

    # Request metadata through the API.
    response = client.get("/api/metadata")

    # Metadata is available even when model loading is not ready.
    assert response.status_code == 200

    # The response must contain exactly ten ordered feature names.
    data = response.get_json()

    # Verify the exact contract needed by the frontend form.
    assert len(data["feature_names"]) == 10

    # Verify that the required experimental-use warning is returned.
    assert "Experimental Machine Learning prediction" in data["experimental_warning"]


def test_missing_input_field_is_rejected(client, valid_payload):
    """Confirm that omitting one required measurement produces a 400 response."""

    # Temporarily mark the service ready so validation runs instead of readiness checks.
    previous_pipeline = model_service.pipeline

    # Use a harmless stub to distinguish validation from model loading.
    model_service.pipeline = DummyPipeline(0)

    try:
        # Remove one required field from the submitted object.
        valid_payload.pop(model_service.feature_names[0])

        # Submit the incomplete object.
        response = client.post("/api/predict", json=valid_payload)

        # Missing fields must be rejected with a validation status.
        assert response.status_code == 400

        # The response must identify validation failure.
        assert "Missing required input fields" in response.get_json()["error"]

    finally:
        # Restore the real pipeline state after the software-only test.
        model_service.pipeline = previous_pipeline


def test_unexpected_input_field_is_rejected(client, valid_payload):
    """Confirm that an extra measurement field produces a 400 response."""

    # Temporarily mark the service ready for validation testing.
    previous_pipeline = model_service.pipeline

    # Use a harmless stub to distinguish validation from model loading.
    model_service.pipeline = DummyPipeline(0)

    try:
        # Add a field that was not in the trained feature set.
        valid_payload["Unexpected Field"] = 123

        # Submit the object containing an unknown feature.
        response = client.post("/api/predict", json=valid_payload)

        # Unexpected fields must be rejected.
        assert response.status_code == 400

        # The response must identify the unknown field.
        assert "Unexpected input fields" in response.get_json()["error"]

    finally:
        # Restore the real pipeline state after the test.
        model_service.pipeline = previous_pipeline


@pytest.mark.parametrize("invalid_value", ["text", True, None, float("inf")])
def test_invalid_numerical_values_are_rejected(client, valid_payload, invalid_value):
    """Confirm that text, booleans, nulls, and infinities are rejected."""

    # Temporarily mark the service ready for validation testing.
    previous_pipeline = model_service.pipeline

    # Use a harmless stub so validation can be tested independently.
    model_service.pipeline = DummyPipeline(0)

    try:
        # Replace one valid measurement with an invalid value.
        valid_payload[model_service.feature_names[0]] = invalid_value

        # Submit the invalid object.
        response = client.post("/api/predict", json=valid_payload)

        # Invalid numerical values must produce a 400 response.
        assert response.status_code == 400

    finally:
        # Restore the real pipeline state after the test.
        model_service.pipeline = previous_pipeline


@pytest.mark.parametrize(("predicted_class", "label"), [(0, "Normal"), (1, "Abnormal")])
def test_class_label_mapping(valid_payload, predicted_class, label):
    """Verify that class 0 maps to Normal and class 1 maps to Abnormal."""

    # Temporarily mark the service ready and replace the pipeline with a class stub.
    previous_pipeline = model_service.pipeline

    # Install the requested numeric prediction for the test.
    model_service.pipeline = DummyPipeline(predicted_class)

    try:
        # Generate a prediction through the real request logic.
        result, error, status_code = model_service.predict(valid_payload)

        # Software label mapping must succeed and return HTTP 200.
        assert error is None

        # The numeric and readable outputs must match the documented mapping.
        assert status_code == 200

        # Verify the exact numeric class.
        assert result["predicted_class"] == predicted_class

        # Verify the exact readable label.
        assert result["label"] == label

    finally:
        # Restore the real pipeline state after the test.
        model_service.pipeline = previous_pipeline


def test_malformed_json_is_rejected(client):
    """Confirm malformed JSON receives a structured 400 response."""

    # Submit malformed text with an application/json content type.
    response = client.post("/api/predict", data="{not-json", content_type="application/json")

    # Malformed JSON must be rejected.
    assert response.status_code == 400

    # The structured response must identify malformed JSON.
    assert "Malformed JSON request" in response.get_json()["error"]
