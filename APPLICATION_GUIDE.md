# Diesel Engine Health Classification MVP - Application Guide

## 1. Purpose

This guide explains how to set up, start, use, test, and stop the Diesel Engine Health Classification MVP.

The application is an academic proof of concept. It predicts a binary experimental class:

- `0` - Normal
- `1` - Abnormal

The prediction must not be used for operational monitoring or safety-critical decisions.

## 2. Requirements

Before starting, confirm that the following items are available:

- Python 3.13 or a compatible Python version
- The project virtual environment at `.venv/`
- The exported model file at `model/diesel_engine_classifier.pkl`
- The exported metadata file at `model/diesel_engine_classifier_metadata.json`
- A modern web browser

## 3. Open the Project

1. Open Visual Studio Code.
2. Open the `Machine_Learning_Project` folder.
3. Open a new terminal in the project root.

The terminal should open in the project folder that contains `backend/`, `frontend/`, `model/`, and `requirements.txt`.

## 4. Activate the Virtual Environment

In a Windows PowerShell terminal, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

A successful activation displays the virtual environment name in the terminal prompt.

If PowerShell prevents script execution, open PowerShell and run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## 5. Install the Required Packages

Install the project dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The required packages include Flask, Flask-Cors, pandas, NumPy, joblib, Scikit-Learn, and pytest.

## 6. Confirm the Model Files

Confirm that both of these files exist:

- `model/diesel_engine_classifier.pkl`
- `model/diesel_engine_classifier_metadata.json`

The PKL file contains the exported fitted Scikit-Learn pipeline. The JSON file contains the exact feature names, units, labels, and model limitations.

Do not retrain or replace the model for normal application use.

## 7. Start the Application

Start Flask from the project root:

```powershell
python backend/app.py
```

The application normally starts on:

```text
http://127.0.0.1:8000
```

Keep the terminal open while using the application. Press `Ctrl+C` in that terminal to stop the server.

## 8. Open the Web Interface

Open a browser and visit:

```text
http://127.0.0.1:8000
```

The page contains:

- The project title and description
- Ten numerical measurement fields
- Engineering units for each field
- A Predict button
- An experimental-use warning
- A Normal or Abnormal result area

## 9. Enter Measurements and Predict

Enter one finite numerical value in each of the ten fields:

1. Engine Speed - rpm
2. Shaft Power - kW
3. Fuel Flow - m³/h
4. Charge Air Press. - kgf/cm²
5. Max. In-Cylinder Press. No.1 - MPa
6. No.1 Exh.Gas Temp. - °C
7. Exh.Gas Temp. Turbine In - °C
8. Cooling Water Temp. Engine Out II - °C
9. Fresh Cooling Water Press. - V
10. LO Temp. Engine Out - °C

Select the Predict button after all fields are complete.

The result is displayed as:

- Normal
- Abnormal

The frontend does not invent engineering operating limits and does not display a confidence percentage.

## 10. Check Application Status

The backend provides health and metadata endpoints.

### Health Check

Open:

```text
http://127.0.0.1:8000/api/health
```

A ready application returns the following information format:

```json
{
  "error": null,
  "model_ready": true,
  "status": "ready"
}
```

### Metadata Check

Open:

```text
http://127.0.0.1:8000/api/metadata
```

This endpoint returns the feature names and experimental-use warning.

## 11. Run Automated Tests

Run the test suite from the project root:

```powershell
python -m pytest tests -v
```

The tests verify application behavior such as:

- Frontend page availability
- API health and metadata responses
- Missing and unexpected fields
- Invalid numerical values
- Exact feature order
- Normal and Abnormal label mapping
- Malformed JSON handling
- Fixed-holdout model performance and acceptance thresholds
- Rejection of an intentionally unacceptable replacement pipeline

The tests verify software behavior and real model performance. They do not change or retrain the machine-learning model.

## 12. Common Problems

### Model is not ready

Confirm that both model files are inside `model/` and restart the application.

### Port 8000 is already in use

Stop the existing application process and start the server again. In the terminal running Flask, press `Ctrl+C` first.

### Missing input fields

Complete all ten fields before selecting Predict.

### Invalid prediction input

Use finite numerical values. Text, Boolean values, empty values, NaN, and infinity are rejected.

### Browser page does not load

Confirm that the terminal displays:

```text
Running on http://127.0.0.1:8000
```

Then refresh `http://127.0.0.1:8000`.

## 13. Stop the Application

Return to the terminal running Flask and press `Ctrl+C`.

The application stops only when the Flask server is stopped.

## 14. Experimental Limitation

The final holdout Balanced Accuracy was 55.49%.

This model is not validated for operational equipment-health monitoring and must not be used for safety-critical decisions.
