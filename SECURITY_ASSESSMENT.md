# Secure Software Development Review

## Project Scope

This assessment reviews the Diesel Engine Health Classification MVP. The application is an academic proof of concept and is not currently presented as production monitoring software.

The following measures would therefore avoid unnecessary production complexity:

- Authentication, HTTPS, rate limiting, audit logging, and cryptographic model verification are future production recommendations.
- They are not represented as features already implemented in the MVP.
- The public dataset and current API do not require additional anonymization for identified personal data, because no direct personal identifiers were found in the reviewed data or API implementation.

## Security Assessment

| Security Area | Risk | Current Implementation | Recommended Mitigation | Priority | MVP or Production |
|---|---|---|---|---|---|
| Input validation | Malicious or unrealistic measurements could reach the SVM; impossible values may create misleading results. | The frontend rejects missing, empty, and non-finite values. The backend rejects JSON values that are booleans, strings, objects, `NaN`, or infinity. It also rejects missing and unexpected fields. | Add documented physical ranges and sensor plausibility checks. | Medium | Range checks: desirable for MVP; required for production. |
| API request validation | Malformed or oversized requests, unexpected callers, or repeated requests could disrupt or misuse the service. | `request.get_json(silent=True)` requires JSON that can be parsed. The request must contain exactly the ten required fields. The direct server binds only to `127.0.0.1`. | Use request-size limits, authentication, rate limiting, restricted CORS origins, and HTTPS behind a trusted reverse proxy. | Medium for local MVP; High for production | Implement production controls before exposing the service beyond localhost. |
| Error handling | Raw exceptions or absolute paths could reveal implementation details. | Debug mode is disabled. The API returns structured JSON errors and codes. Health responses include a startup load error. | Hide raw exception text from clients and log sanitized exceptions server-side. Keep public health responses generic. | Medium | Recommended for MVP improvement; required for production. |
| Safe loading of the exported SVM model | Joblib deserializes pickle-compatible artifacts. Loading an attacker-controlled artifact could execute arbitrary code. | The pipeline is loaded once at startup, and the code verifies that the artifact has a callable `predict` method and that metadata identifies ten unique features. | Restrict model-file permissions and loading directories. Add signed or cryptographically checksummed artifacts and verify pipeline types. | High | Local integrity checks are appropriate for the MVP; cryptographic verification is critical for production. |
| Dependency management | Vulnerable or incompatible packages could introduce security defects or reduce reproducibility. | The virtual environment is documented. Flask-Cors and Scikit-Learn are pinned, while other dependencies use minimum versions. | Add a lock file, software bill of materials, automated vulnerability scanning, and reproducible installs. Pin all runtime dependencies. | Medium | Basic locking and scanning are recommended for MVP; complete controls are required for production. |
| Data privacy and confidentiality | Operational measurements could reveal equipment condition or operating practices. | The API does not contain a database, request-retention mechanism, or prediction logging. The supplied data is public experimental equipment data. | Document data collection, retention, access, and deletion rules. Production systems should encrypt sensitive data in transit and at rest and minimize logging. | Low for current public data; High for production | No additional control is evident as necessary for the public MVP dataset. |
| Data anonymization and pseudonymization | Future generator records may become linkable to a facility, asset, operator, or individual. | No direct personal identifiers were identified in the current dataset or API. Experimental metadata includes `run_id`, `scenario`, `nominal_load`, and `source_file`. | **Anonymization** removes identifying information so individuals cannot reasonably be reidentified. **Pseudonymization** replaces identifiers with alternative values, but reidentification may remain possible using a separately protected mapping. | High for production; Low for current MVP | For future use, replace customer-site or serial identifiers with controlled pseudonyms and store the mapping separately. |
| Exposure of internal application information | Broad CORS or detailed health messages could disclose service structure and artifact state. | The application binds locally and disables Flask debug mode. CORS is currently enabled globally. Metadata and health endpoints expose service contract and readiness information. | Restrict CORS to approved origins and limit public health/error details. Separate detailed diagnostics from public responses. | Medium | Local restrictions are sufficient for MVP; origin controls and hardened diagnostics are required for production. |
| Model artifact integrity | Replacement or accidental modification of the PKL file could alter predictions without detection. | Tests verify artifact loading, model structure, prediction shape, metadata, and fixed-holdout performance. | Compute and validate an approved SHA-256 digest or cryptographic signature before startup and during CI/CD deployment. | High | Behavior and performance tests are useful for MVP; cryptographic verification is critical for production. |
| Experimental-use warnings | Users may mistake limited academic performance for operational reliability. | The HTML interface and `/api/metadata` display an experimental-use warning. The README and application guide explicitly exclude safety-critical use. | Preserve prominent warnings in every interface and API response. Production release should require formal validation, approved procedures, and controlled role-based access rather than relying only on warnings. | High | Required throughout the MVP and production lifecycle. |

## Distinction Between Implemented Controls and Recommendations

The following controls are implemented or directly evidenced in the current project:

- Exact ten-feature request validation.
- Boolean, non-numeric, missing, extra, `NaN`, and infinity rejection.
- Structured API error responses.
- Flask debug mode disabled.
- Local-only direct server binding.
- Startup model loading with callable-prediction and metadata checks.
- Fixed-holdout performance tests and an unacceptable-replacement guard.
- Visible experimental-use warnings.

The following controls are recommendations for future deployment and are **not implemented** in the local academic MVP:

- Authentication and authorization.
- HTTPS/TLS communication.
- Request rate limiting and capacity controls.
- Audit logging and security-event monitoring.
- Cryptographic model artifact verification.
- Restricted CORS origins.
- Restricted data retention and access controls.
- Production physical-range validation policy.

## Anonymization and Pseudonymization

The current source dataset is public experimental equipment data. No direct personal identifiers were identified, so additional anonymization of the reviewed public dataset does not appear necessary for this MVP.

In a real monitoring application, identifiers should be classified as direct or indirect identifiers. Pseudonymization can replace customer-site or generator-serial identifiers with values such as `SITE_001` or `GEN_001`, but it does not remove reidentification risk. The original-to-pseudonym mapping must be separately protected, access-controlled, logged, and retained only as necessary.

Anonymization would require removing or transforming identifying information so that reasonable reidentification is no longer possible. It is generally appropriate for public or aggregate datasets; pseudonymization is more appropriate when controlled re-linking remains operationally necessary.

## Production Roadmap

### 1. Before External Deployment

1. Enable HTTPS and restrict CORS origins.
2. Add authentication and role-based authorization.
3. Add request-size limits and rate limiting.
4. Replace detailed internal startup errors with generic public responses.
5. Add server-side audit and operational logs without storing unnecessary sensor payloads.

### 2. Before Model Replacement

1. Require signed or SHA-256 checksummed model artifacts.
2. Verify artifact provenance in CI/CD.
3. Separate build, approval, deployment, and rollback permissions.
4. Retain fixed-holdout performance evidence for every deployment candidate.
5. Keep one reversible rollback artifact and a deployment approval record.

### 3. Before Real-Generator Operation

1. Complete a formal data protection impact assessment.
2. Define asset identifiers and pseudonymization rules.
3. Validate sensor ranges and alarm semantics with domain experts.
4. Establish access, retention, deletion, backup, and incident-response procedures.
5. Obtain independent verification and formal operational approval.

## Fuel-Cell Generator Reflection

If adapted to real fuel-cell generator monitoring, secure development would treat sensor measurements, operating profiles, maintenance records, failure labels, and asset identifiers as operationally sensitive information. Data collection should follow a clear purpose and retention policy. Direct identifiers should be removed where possible, and pseudonymous identifiers should be used when controlled re-linking is needed.

The application would require encrypted communication, authenticated API access, role-based authorization, controlled CORS, request limits, structured audit records, secure model provenance, and formal incident-response processes. Replacement models should pass integrity verification, fixed-holdout performance gates, drift monitoring, and documented approval before deployment.

The existing MVP demonstrates useful defensive foundations: finite-number validation, exact feature names, structured failures, local binding, controlled startup loading, and prominent experimental-use warnings. These foundations should be expanded and independently validated rather than replaced before production use.
