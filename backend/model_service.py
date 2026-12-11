"""Load and use the already-exported Scikit-Learn model safely."""

from __future__ import annotations

# Import JSON for reading the exported metadata description.
import json

# Import math so the API can reject NaN and infinite numbers.
import math

# Import pathlib to build paths independently of the operating system.
from pathlib import Path

# Import typing helpers for clear Python type annotations.
from typing import Any

# Import NumPy for finite-value checks and numeric array handling.
import numpy as np

# Import pandas to provide the model pipeline with named columns.
import pandas as pd

# Import joblib to load the exported pipeline artifact.
import joblib


class ModelArtifactError(RuntimeError):
    """
    Describe an unavailable, unreadable, or incompatible model artifact.

    The Flask startup code catches this type of error and displays it in
    the application health status without retraining or replacing the model.
    """


# Define the verified feature names until metadata is present.
# Their order must match the order used during model training.
DEFAULT_FEATURE_NAMES = [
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


class ModelService:
    """Own the loaded pipeline and expose validation and prediction operations."""

    def __init__(self, project_root: Path) -> None:
        """
        Initialize one model service for a project directory.

        Args:
            project_root: Repository root containing model/, backend/, and frontend/.

        The constructor does not load the model.  Loading is performed once
        through load(), allowing the application to report startup errors.
        """

        # Store the project root as a resolved absolute path.
        self.project_root = project_root.resolve()

        # Point to the required model artifact in the existing model folder.
        self.model_path = self.project_root / "model" / "diesel_engine_classifier.pkl"

        # Point to the required metadata artifact in the existing model folder.
        self.metadata_path = self.project_root / "model" / "diesel_engine_classifier_metadata.json"

        # The pipeline is loaded only once and reused by every request.
        self.pipeline: Any | None = None

        # Start with the verified feature names from the prepared dataset.
        self.feature_names = list(DEFAULT_FEATURE_NAMES)

        # Metadata remains empty until the JSON artifact is loaded successfully.
        self.metadata: dict[str, Any] = {}

        # A startup error is stored so health endpoints can report it clearly.
        self.load_error: str | None = None

    def load(self) -> None:
        """
        Load the metadata JSON and exported Scikit-Learn pipeline once.

        Raises:
            ModelArtifactError: When an artifact is missing or cannot be loaded.

        This method does not fit, retrain, or recreate the machine-learning model.
        """

        # Fail clearly if the pipeline file has not been supplied yet.
        if not self.model_path.is_file():
            self.load_error = f"Missing model artifact: {self.model_path.name}"
            raise ModelArtifactError(self.load_error)

        # Fail clearly if the metadata file has not been supplied yet.
        if not self.metadata_path.is_file():
            self.load_error = f"Missing metadata artifact: {self.metadata_path.name}"
            raise ModelArtifactError(self.load_error)

        try:
            # Read metadata before loading the pipeline for feature-order verification.
            with self.metadata_path.open("r", encoding="utf-8") as metadata_file:
                self.metadata = json.load(metadata_file)

            # Extract the exact feature order when the JSON uses common key names.
            extracted_names = self._extract_feature_names(self.metadata)

            # Replace the fallback names only after metadata explicitly provides a list.
            if extracted_names:
                self.feature_names = extracted_names

            # Require exactly ten unique features for this MVP contract.
            if len(self.feature_names) != 10 or len(set(self.feature_names)) != 10:
                raise ModelArtifactError("Metadata must contain exactly ten unique feature names.")

            # Load the fitted pipeline through joblib without fitting or retraining it.
            self.pipeline = joblib.load(self.model_path)

            # Confirm that a callable predict method exists before accepting requests.
            if not callable(getattr(self.pipeline, "predict", None)):
                raise ModelArtifactError("The model artifact does not provide a predict method.")

            # Clear the startup error after all loading checks succeed.
            self.load_error = None

        except ModelArtifactError:
            # Preserve the intentional validation error for the health endpoint.
            raise

        except Exception as error:
            # Convert a low-level file or deserialization error into a clear exception.
            raise ModelArtifactError(f"Unable to load exported model artifacts: {error}") from error

    def _extract_feature_names(self, metadata: dict[str, Any]) -> list[str]:
        """
        Extract the feature list while preserving its training-time order.

        Args:
            metadata: Parsed JSON dictionary from the exported metadata file.

        Returns:
            list[str]: Extracted feature names, or an empty list when unavailable.
        """

        # Check a direct feature_names list in the metadata JSON.
        candidate = metadata.get("feature_names")

        # Check a direct feature_order list if feature_names is unavailable.
        if candidate is None:
            candidate = metadata.get("feature_order")

        # Check input_features if it contains a list of strings or dictionaries.
        if candidate is None:
            candidate = metadata.get("input_features")

        # Return no names when the JSON shape does not provide a usable list.
        if not isinstance(candidate, list):
            return []

        # Convert dictionary entries to their name field when necessary.
        names: list[str] = []

        # Inspect each metadata entry while preserving list order.
        for entry in candidate:
            if isinstance(entry, str):
                names.append(entry)
            elif isinstance(entry, dict):
                name = entry.get("name") or entry.get("feature_name")
                if isinstance(name, str):
                    names.append(name)

        # Return all extracted names for the caller to validate.
        return names

    def is_ready(self) -> bool:
        """
        Report whether the exported pipeline is available for prediction.

        Returns:
            bool: True when a pipeline object has been loaded; otherwise False.
        """

        # A ready service has a pipeline object that can make predictions.
        return self.pipeline is not None

    def validate_payload(self, payload: Any) -> tuple[dict[str, float] | None, str | None]:
        """
        Validate a request object and convert its measurements to Python floats.

        Args:
            payload: Parsed JSON request body.

        Returns:
            tuple: A validated dictionary and error text, or a missing value and error.
        """

        # The top-level request must be a JSON object.
        if not isinstance(payload, dict):
            return None, "Request body must be a JSON object."

        # Determine the names supplied by the client.
        supplied_names = set(payload.keys())

        # Determine the names required by the loaded metadata.
        required_names = set(self.feature_names)

        # Reject extra fields so incorrect feature sets cannot reach the model.
        unexpected_names = sorted(supplied_names - required_names)

        # Return a focused error when unexpected fields are present.
        if unexpected_names:
            return None, f"Unexpected input fields: {', '.join(unexpected_names)}"

        # Reject missing fields before attempting numeric conversion.
        missing_names = [name for name in self.feature_names if name not in payload]

        # Return a focused error naming every missing measurement.
        if missing_names:
            return None, f"Missing required input fields: {', '.join(missing_names)}"

        # Convert each feature in metadata order after type validation.
        validated: dict[str, float] = {}

        # Inspect every required measurement explicitly.
        for name in self.feature_names:
            value = payload[name]

            # Booleans are not accepted as numerical engine measurements.
            if isinstance(value, bool):
                return None, f"{name} must be a finite numerical value."

            # Strings and objects are rejected rather than implicitly converted.
            if not isinstance(value, (int, float, np.integer, np.floating)):
                return None, f"{name} must be a finite numerical value."

            # Convert supported numeric types to a Python float.
            numeric_value = float(value)

            # Reject values that pandas or the scaler cannot process safely.
            if not math.isfinite(numeric_value):
                return None, f"{name} must be a finite numerical value."

            # Store the successfully validated value.
            validated[name] = numeric_value

        # Return the validated payload in the required feature order.
        return validated, None

    def predict(self, payload: Any) -> tuple[dict[str, Any] | None, str | None, int | None]:
        """
        Generate one experimental binary prediction from a complete request object.

        Args:
            payload: Parsed JSON containing all ten named measurements.

        Returns:
            tuple: Prediction data, error text, and an HTTP-style status code.
        """

        # Prevent prediction calls while the required artifacts are unavailable.
        if not self.is_ready():
            return None, "Model is not ready. Load the required exported artifacts first.", 503

        # Perform strict payload validation before constructing model input.
        validated, validation_error = self.validate_payload(payload)

        # Return an HTTP-friendly validation message when validation fails.
        if validation_error:
            return None, validation_error, 400

        # Build a one-row DataFrame with exact metadata names and order.
        model_input = pd.DataFrame([[validated[name] for name in self.feature_names]], columns=self.feature_names)

        try:
            # Call only the already-fitted pipeline; do not fit or scale separately.
            prediction = self.pipeline.predict(model_input)

        except Exception as error:
            # Hide low-level library details but provide a stable API error.
            return None, f"Prediction failed: {error}", 500

        # Require exactly one predicted row from the one-row input.
        if len(prediction) != 1:
            return None, "Prediction pipeline did not return exactly one result.", 500

        # Convert the NumPy scalar to an ordinary Python integer when possible.
        raw_class = prediction[0]

        # Convert the numeric prediction into a JSON-safe integer.
        try:
            predicted_class = int(raw_class)
        except (TypeError, ValueError):
            return None, "Prediction pipeline returned an unsupported class value.", 500

        # Do not invent labels beyond the documented binary target.
        if predicted_class not in (0, 1):
            return None, f"Unsupported predicted class: {predicted_class}", 500

        # Map the numerical class to the readable requested label.
        label = "Normal" if predicted_class == 0 else "Abnormal"

        # Return the minimal structured prediction response.
        return {"predicted_class": predicted_class, "label": label}, None, 200

    def metadata_response(self) -> dict[str, Any]:
        """
        Build the public metadata dictionary returned to API clients.

        Returns:
            dict[str, Any]: Feature, unit, label, readiness, and warning information.
        """

        # Return feature names, units, and warning even before artifacts are loaded.
        return {
            "feature_names": self.feature_names,
            "features": self.metadata.get("features", []),
            "engineering_units": self.metadata.get("engineering_units", {}),
            "class_labels": self.metadata.get("class_labels", {0: "Normal", 1: "Abnormal"}),
            "model_ready": self.is_ready(),
            "experimental_warning": (
                "Experimental Machine Learning prediction. Not validated for operational "
                "equipment-health monitoring or safety-critical decisions."
            ),
        }
