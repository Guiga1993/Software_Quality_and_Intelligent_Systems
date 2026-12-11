"""
Create the Flask web application used by the Diesel Engine Health MVP.

This file defines the HTTP routes.  It delegates model loading, input
validation, and prediction generation to ModelService in model_service.py.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

# Flask provides the web server and HTTP route decorators used below.
from flask import Flask, jsonify, request

# Flask-Cors permits browser requests when frontend and backend origins differ.
from flask_cors import CORS

# pathlib provides operating-system-independent paths to project folders.
from pathlib import Path


# ============================================================
# 2. PROJECT AND FRONTEND LOCATIONS
# ============================================================

# PROJECT_ROOT is the parent folder of backend/, such as the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# FRONTEND_FOLDER identifies the static HTML, CSS, and JavaScript files.
FRONTEND_FOLDER = PROJECT_ROOT / "frontend"


# ============================================================
# 3. MODEL-SERVICE IMPORT
# ============================================================

# A relative import works when app.py is loaded as part of the backend package.
try:
    from .model_service import ModelArtifactError, ModelService

# A direct import works when app.py is executed as a standalone Python file.
except ImportError:
    from model_service import ModelArtifactError, ModelService


# ============================================================
# 4. ONE-TIME MODEL SERVICE INITIALIZATION
# ============================================================

# The service instance stores the pipeline after startup loading.
# Reusing this object prevents the exported model from being reloaded per request.
model_service = ModelService(PROJECT_ROOT)

# Startup attempts to load both exported artifacts once.
try:
    model_service.load()

# Missing or invalid artifacts are retained as a readable startup status.
except ModelArtifactError as error:
    model_service.load_error = str(error)


# ============================================================
# 5. FLASK APPLICATION CONFIGURATION
# ============================================================

# Create the Flask application and configure frontend as the static folder.
app = Flask(__name__, static_folder=str(FRONTEND_FOLDER), static_url_path="")

# Allow the browser to communicate with the backend API.
CORS(app)


# ============================================================
# 6. FRONTEND ROUTE
# ============================================================

# GET / serves the main HTML page.
@app.get("/")
def serve_frontend():
    """
    Return the frontend index page.

    Returns:
        str: The complete contents of frontend/index.html.
    """

    # Read the page explicitly so the route does not depend on send-file behavior.
    return (FRONTEND_FOLDER / "index.html").read_text(encoding="utf-8")


# ============================================================
# 7. MODEL HEALTH ROUTE
# ============================================================

# GET /api/health reports whether startup model loading succeeded.
@app.get("/api/health")
def health():
    """
    Report whether the exported pipeline is ready for prediction.

    Returns:
        Response: A JSON readiness object and HTTP status 200 or 503.
    """

    # Ready models return success; missing or invalid artifacts return 503.
    status_code = 200 if model_service.is_ready() else 503

    # Return only operational status, readiness, and a clear startup error.
    return jsonify({
        "status": "ready" if model_service.is_ready() else "not_ready",
        "model_ready": model_service.is_ready(),
        "error": model_service.load_error,
    }), status_code


# ============================================================
# 8. METADATA ROUTE
# ============================================================

# GET /api/metadata exposes the public feature contract and warning.
@app.get("/api/metadata")
def metadata():
    """
    Return public model metadata used to describe the application contract.

    Returns:
        Response: Feature names, units, labels, readiness, and limitations.
    """

    # metadata_response excludes the serialized pipeline itself.
    return jsonify(model_service.metadata_response())


# ============================================================
# 9. PREDICTION ROUTE
# ============================================================

# POST /api/predict receives measurements and returns one binary result.
@app.post("/api/predict")
def predict():
    """
    Receive ten measurements and return Normal or Abnormal.

    Returns:
        Response: A prediction JSON object or a structured validation/API error.
    """

    # silent=True prevents Flask from replacing malformed JSON with an HTML error.
    payload = request.get_json(silent=True)

    # No parsed object means malformed JSON or a non-JSON request body.
    if payload is None:
        return jsonify({
            "error": "Malformed JSON request.",
            "error_code": "MALFORMED_REQUEST",
        }), 400

    # The service validates fields and calls the already-fitted pipeline.
    result, error, status_code = model_service.predict(payload)

    # Validation and prediction failures are returned as structured JSON.
    if error:
        return jsonify({
            "error": error,
            "error_code": (
                "PREDICTION_ERROR"
                if status_code == 500
                else "VALIDATION_ERROR"
            ),
        }), status_code

    # A successful response contains predicted_class and a readable label.
    return jsonify(result)


# ============================================================
# 10. DIRECT APPLICATION STARTUP
# ============================================================

# This block runs only when python backend/app.py is executed directly.
if __name__ == "__main__":

    # Bind locally on port 8000 and disable Flask debug mode for this MVP.
    app.run(host="127.0.0.1", port=8000, debug=False)
