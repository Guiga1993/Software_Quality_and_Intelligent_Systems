# SECTION F: IMPLEMENTATION PRIORITY

| Priority | Requirement ID | Required Change | Relevant File or Component | Acceptance Criterion |
|---|---|---|---|---|
| 1 | R3 | Execute the complete ML notebook in a fresh Google Colab runtime. | `notebooks/Diesel_Engine_Classifier.ipynb` | All code and Markdown sections execute in order without manual path adjustments or errors. |
| 2 | R5 | Add a PyTest model performance acceptance test. | `tests/` | A fixed holdout dataset and justified thresholds produce clear pass/fail results. |
| 3 | R2 | Demonstrate actual normalization or formally explain the StandardScaler-only implementation. | `notebooks/Diesel_Engine_Classifier.ipynb` | The notebook includes verified executable normalization evidence or clearly distinguishes standardization from normalization. |
| 4 | R8 | Create a demonstration video under three minutes. | Submission package or repository link | Video shows the running application, input, backend call, model loading/prediction, and warning. |
| 5 | R7 | Publish and verify a public GitHub repository. | `.git/`, repository root | The notebook, app, test suite, model artifacts, README, and application guide are accessible publicly. |
| 6 | R6 | Create the secure-development reflection. | Repository Markdown documentation | The reflection documents implemented and recommended security practices. |
| 7 | R4 | Improve real-pipeline end-to-end verification. | `tests/test_app.py`, `backend/model_service.py` | A test or documented smoke check confirms the real exported pipeline predicts successfully. |
| 8 | R6 / R7 | Add repository hygiene and public submission configuration. | `.gitignore`, license, CI configuration | Temporary files are excluded and public repository contents are traceable. |
