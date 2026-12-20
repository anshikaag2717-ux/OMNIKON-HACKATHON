# Student Dropout Risk Prediction System - ML Backend

This folder contains the machine-learning and backend component of the **Student Dropout Risk Prediction System**.

The system takes student information, predicts the probability of dropout risk, identifies the student's risk level, explains the major factors contributing to that risk, and generates relevant recommendations.

## How It Works

The ML backend follows this flow:

```text
Student Data
     ↓
FastAPI /predict
     ↓
Input Validation
     ↓
Preprocessing
     ↓
Trained ML Model
     ↓
Dropout Probability
     ↓
Risk Level
     ↓
Risk Factor Explanation
     ↓
Recommendations
     ↓
JSON Response
```

The system produces:

* **Relative risk percentile**: how the student ranks against the reference students (a ranking, not a probability)
* **Risk level / band**: High priority, Elevated or Standard, based on advisor capacity
* **Risk probability and percentage**: the model's estimated dropout probability on the benchmark dataset
* **Risk-increasing factors** and **risk-reducing factors**, each with a direction and a plain-language explanation
* **Recommendations based on the risk factors**

> The model (v2.0.0) is trained on a benchmark dataset of unverified provenance. Its outputs demonstrate an advisor-triage workflow; they are not suitable for real decisions about students. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

### Risk Levels

Bands are defined by **advisor capacity**: students are ranked by score, and the cut-offs separate the top 10% and top 30% of the reference students (cross-validated training scores).

| Risk level | Label | Policy | Score cut-off | Observed dropout rate (test split) |
| ---------- | ----- | ------ | ------------- | ---------------------------------- |
| High | High priority | top 10% | ≥ 0.583 | 71.9% |
| Medium | Elevated | next 20% | ≥ 0.299 | 42.5% |
| Low | Standard | remaining 70% | < 0.299 | 10.9% |

The cut-offs live in `models/risk_bands.json`, written by `train.py`. "Low" is not "safe": about one in three dropouts in the test split fell in the Low band.

---

## Project Structure

```text
ML/
├── API/
│   ├── main.py               FastAPI application (routes, errors, CORS)
│   ├── students.py           Student CRUD routes (/students)
│   ├── assessments.py        assessment history routes (/assessments, /students/{id}/assessments)
│   ├── interventions.py      intervention routes (/interventions, /students/{id}/interventions)
│   ├── schemas.py            request/response schemas (generated from feature metadata)
│   ├── config.py             settings from environment variables (CORS origins, log level), logging setup
│   ├── model_state.py        keeps the loaded model; retries failed loads at most every 30 s
│   └── db/                   database layer (M3): connection, models, Pydantic read views, student, assessment and intervention queries
│
├── migrations/               Alembic migrations (versions/) for the PostgreSQL schema
├── alembic.ini               Alembic configuration (no credentials; uses DATABASE_URL)
├── .env.example              placeholder settings; copy to .env (gitignored)
│
├── DATA/
│   ├── student_dropout_dataset.csv
│   └── eda_summary.csv
│
├── docs/
│   └── MODEL_CARD.md         dataset, preprocessing, model, evaluation, fairness
│
├── experiments/
│   └── m1_experiments.py     evidence for the M1 design (features, calibration, subgroup)
│
├── models/
│   ├── dropout_model.joblib  the live model (v2) the API uses
│   ├── feature_metadata.json inputs, valid values, training statistics, labels
│   ├── risk_bands.json       band cut-offs and percentile reference
│   └── archive/
│       └── dropout_model_v1.joblib  the original model, kept for comparison
│
├── reports/
│   ├── evaluation_report.json  final model evaluation, written by train.py
│   ├── m1_experiments.json     experiment results
│   └── figures/                reliability curves, score distribution
│
├── src/
│   ├── model_service.py      loads artifacts once; validation, scoring, explanations
│   ├── predict.py
│   ├── Explain_model.py
│   ├── explain.py
│   ├── recommendation.py
│   ├── student_risk.py
│   └── test_*.py             manual example scripts
│
├── tests/                    automated tests (pytest)
│
├── train.py                  reproducible training, evaluation and promotion
├── eda.ipynb                 exploratory data analysis
├── training.ipynb            original training/model-comparison notebook
├── requirements.txt          runtime dependencies (API + train.py)
└── requirements-dev.txt      notebooks, plotting and tests
```

File and folder names are case-sensitive on Linux and macOS (and in Python imports on every platform): use `API`, `DATA`, `Explain_model.py` and `recommendation.py` exactly as written.

### `src/predict.py`

Handles the actual prediction.

* Validates the student data (see below) through `model_service.py`
* Returns the estimated dropout probability, relative risk percentile and risk band
* Raises `model_service.InvalidStudentData`, listing every problem, for data that cannot be scored: a missing required value, a wrong type, an out-of-range number (e.g. GPA outside 0-4), or an unknown category (e.g. "Computer Science" instead of "CS")

### `src/model_service.py`

The single place where the model, `feature_metadata.json` and `risk_bands.json` are loaded (once per process). It validates inputs, scores students and computes explanations. Gender is not a model input; it is accepted in requests but ignored.

### `src/Explain_model.py`

Explains a prediction using the Logistic Regression coefficients.

* Each factor states the input, the direction, and the comparison, e.g. *"GPA (1.5 on a 0-4 scale) is below the training average (2.31); lower values are associated with higher predicted risk."*
* Categorical inputs are compared with the average student, so one-hot encoding cannot produce misleading directions, and encoded column names are never shown
* Factors are described as associations, not causes

### `src/explain.py`

Contains an older, rule-based explanation (fixed cut-offs on GPA, stress, attendance and so on). It is **not used by the API**; `Explain_model.py` is.

### `src/recommendation.py`

Generates recommendations based on the student's:

* Risk level
* Contributing risk factors

Examples include:

* Academic mentoring
* Academic planning support
* Travel-related support
* Attendance intervention
* Wellbeing support

### `src/student_risk.py`

Combines the prediction, explanation, and recommendation components into one complete student risk assessment.

### `API/main.py`

Contains the FastAPI application. Routes are thin: they validate the request, call the model service, and turn problems into clear HTTP errors.

* Exposes `GET /`, `GET /model-info` and `POST /predict`, and includes the Student routes from `API/students.py`
* Validates student input with a Pydantic schema generated from `models/feature_metadata.json` (`API/schemas.py`)
* Calls `student_risk.assess_student()`, which validates and scores each student once
* Configures CORS from an environment variable (`API/config.py`)

### `models/dropout_model.joblib`

Contains the saved trained model/pipeline used for prediction.

---

## Dataset

The model was developed using a dataset containing **10,000 student records**.

The dataset contains academic, demographic, financial, behavioral, and other student-related features.

Missing values were present in:

* `Family_Income`
* `Study_Hours_per_Day`
* `Stress_Index`
* `Parental_Education`

These missing values are handled by the preprocessing pipeline.

Categorical features are also encoded during preprocessing.

Every column, the target variable, the preprocessing steps and the model settings are documented in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Model Development

Three models were trained and compared in `training.ipynb`:

* Logistic Regression
* Random Forest
* XGBoost

The project does not select a model based only on accuracy. Since the purpose is to identify students who may be at risk, **recall and ROC-AUC are important considerations**.

The final prediction system uses the trained model saved in:

```text
models/dropout_model.joblib
```

The current model is **v2.0.0** (M1): Logistic Regression without Gender, without the redundant `Semester_GPA`/`CGPA` columns, and without class weighting, so its probabilities are calibrated. On the held-out test split it ranks students as well as the original model (ROC-AUC 0.8205 vs 0.8204) while its probabilities are far more reliable (Brier score 0.134 vs 0.174). The evidence is in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

### Re-training the model

From the project root:

```bash
python ML/experiments/m1_experiments.py   # optional: regenerate the design evidence and figures
python ML/train.py --require-match        # retrain, evaluate, confirm it equals the live model
```

`train.py` uses the same fixed data split, makes every modelling choice from cross-validated training data, evaluates once on the test split, and writes `reports/evaluation_report.json`. The new model, feature metadata and risk bands are saved to `ML/models/candidate/`, **not** over the live files. `--require-match` fails if the candidate differs from the live model.

To install a newly trained model:

```bash
python ML/train.py --promote
```

This installs the candidate only if every promotion check passes (Gender not an input, ROC-AUC not worse than the original by more than 0.005, better Brier score and log loss, sensible risk bands), and archives the current live model first.

### Running the tests

```bash
pip install -r ML/requirements-dev.txt
python -m pytest ML/tests
```

The tests check reproducibility (data split, live model, archived original), that Gender is absent and has no effect, prediction consistency, calibration, risk bands, explanation directions, input validation, and the API: every endpoint, 422 responses for each kind of invalid input, Gender having no effect, the response schema, 500/503 handling without leaking internals, CORS, and that the model is loaded once and run once per request. `tests/test_api_reliability.py` covers startup without metadata, log format and duplicate-free logging, that error messages never contain submitted values, the 30-second retry and recovery after a model-loading failure (including concurrent requests), and the `/model-info` contract with missing or malformed evaluation reports.

---

## API

The backend runs as a FastAPI application (`ML/API/`). It loads the model once at startup and exposes three prediction endpoints (`GET /`, `GET /model-info`, `POST /predict`), which need no database, and fifteen endpoints that need the database: the [Student API](#student-api-stage-2) (5), [risk assessments](#risk-assessments-stage-3) (4), [interventions](#interventions-stage-4) (5) and the [dashboard summary](#dashboard-summary-stage-6) (1).

### Configuration

| Environment variable | Default | Meaning |
| -------------------- | ------- | ------- |
| `STUDENT_ROOT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins allowed to call the API (CORS). The default is the local Vite dev server only. Setting the variable **replaces** the default list. `*` (any origin) works only if you set it explicitly; it is logged as a warning and should not be used in production. A malformed value (e.g. `localhost:5173` without `http://`) stops the server at startup. **CORS is not access control**: it only decides which browser pages may *read* responses. The server still answers requests from other origins, and scripts, `curl` or other non-browser clients are not affected at all. |
| `STUDENT_ROOT_LOG_LEVEL` | `INFO` | Level for the application's own log messages: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. An unknown value stops the server at startup. Uvicorn's own messages (access log, startup banner) are controlled by Uvicorn, e.g. `--log-level`. |

The methods the API uses (`GET`, `POST`, `PATCH`, `DELETE`) and the `Content-Type` header are allowed cross-origin; no cookies/credentials are used (there is no authentication yet).

Example (PowerShell), for a deployed frontend plus local development:

```powershell
$env:STUDENT_ROOT_CORS_ORIGINS = "https://advisor.example.edu,http://localhost:5173"
```

### Start the API

From the project root, after installing `ML/requirements.txt` (see [Installation](#installation)):

```bash
uvicorn ML.API.main:app --reload
```

(From inside `ML/`, use `uvicorn API.main:app --reload`.)

The API runs at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

### When model files are missing or broken

The four files the API reads behave differently, because they are needed at different times:

| File | If missing, unreadable or incomplete |
| ---- | ------------------------------------ |
| `models/feature_metadata.json` | **The server does not start.** It defines the inputs, so the request schema is built from it when the API is imported. The log names the file and what is wrong, e.g. `CRITICAL student_root.api: Cannot start the API: Model metadata file models/feature_metadata.json is missing. ...` (or "is not valid JSON", or "is incomplete (missing: numeric_features[GPA].valid_range)"). |
| `models/dropout_model.joblib`, `models/risk_bands.json` | **The server starts, but cannot predict.** `GET /` returns 503 with `"status": "unavailable"`; `/predict` and `/model-info` return 503 `model_unavailable`, with a `Retry-After` header. The failure is logged once, with its traceback. Loading is retried **at most every 30 seconds** (concurrent requests share one attempt), so restoring the file brings the API back without a restart; the recovery is logged. A model that does not match the metadata, or a `risk_bands.json` missing a required key, counts as broken in the same way. |
| `reports/evaluation_report.json` | **Everything works**; `GET /model-info` returns `"evaluation": null` and a warning is logged once. The same happens if the report is incomplete, has values of the wrong type, or describes a different model version. A report is never shown in part. |

### Logs

The application writes one line per event to standard error, with timestamp, level and logger name, for example:

```text
2026-12-15T17:37:59+0530 INFO     student_root.api.model: Model artifacts loaded: model version 2.0.0
2026-12-15T17:38:21+0530 ERROR    student_root.api.model: Model artifacts could not be loaded; prediction endpoints return 503. Retrying at most every 30 s.
Traceback (most recent call last):
  ...
```

Unexpected errors are logged with their full traceback (logger `student_root.api`); clients only ever receive the generic error body. Student input values are not written to the log by the application. **Database errors** are an exception to the full-traceback rule: PostgreSQL's error text can quote row values (for example `DETAIL: Failing row contains (...)`), so for any error that is or wraps a database error the log contains only a summary (error class, SQLSTATE, and the table, column and constraint names where PostgreSQL reports them) and the traceback's code locations (file, line, source line), with **no exception messages**. SQL parameters are hidden as well (`hide_parameters=True`). Errors unrelated to the database are logged with their messages. The application's loggers do not pass records on to the root logger, so each message appears once even if another log configuration is added.

### Endpoints

| Method and path | Purpose | Responses |
| --------------- | ------- | --------- |
| `GET /` | Health check: is the API up, is the model loaded, which version | 200, or 503 if the model is not loaded |
| `GET /model-info` | Model version, every input with its valid range/categories and whether it is required, ignored fields, risk-band definitions and cut-offs, and the evaluation figures recorded in `reports/evaluation_report.json` (test ROC-AUC, Brier score, band dropout rates, baselines; `null` if the report is unavailable). The exact structure is the `ModelInfoResponse` schema at `/docs` | 200, 503 |
| `POST /predict` | Risk assessment for one student | 200, 422, 500, 503 |
| `/students` ... | Student records (needs the database) | see [Student API](#student-api-stage-2) |
| `POST /students/{id}/assess`, `/assessments` ... | Stored risk assessments (needs the database) | see [Risk assessments](#risk-assessments-stage-3) |
| `/students/{id}/interventions`, `/interventions` ... | Advisor interventions, synthetic/demo data only (needs the database) | see [Interventions](#interventions-stage-4) |
| `GET /dashboard/summary` | Counts for the advisor dashboard (needs the database) | see [Dashboard summary](#dashboard-summary-stage-6) |

`GET /` response:

```json
{"message": "Student Dropout Risk API is running", "status": "healthy", "model_loaded": true, "model_version": "2.0.0", "api_version": "2.0.0"}
```

### `POST /predict` request

| Field | Type | Valid values | Required |
| ----- | ---- | ------------ | -------- |
| `Age` | number | 14-80 | yes |
| `Attendance_Rate` | number (%) | 0-100 | yes |
| `Assignment_Delay_Days` | number | 0-365 | yes |
| `Travel_Time_Minutes` | number | 0-600 | yes |
| `GPA` | number | 0-4 | yes |
| `Family_Income` | number | 0-10,000,000 | no (imputed) |
| `Study_Hours_per_Day` | number | 0-24 | no (imputed) |
| `Stress_Index` | number | 1-10 | no (imputed) |
| `Internet_Access`, `Part_Time_Job`, `Scholarship` | text | `"Yes"`, `"No"` | yes |
| `Semester` | text | `"Year 1"` ... `"Year 4"` | yes |
| `Department` | text | `"Arts"`, `"Business"`, `"CS"`, `"Engineering"`, `"Science"` | yes |
| `Parental_Education` | text | `"High School"`, `"Bachelor"`, `"Master"`, `"PhD"` | no (imputed) |
| `Gender`, `Semester_GPA`, `CGPA` | text / number / number | accepted for backward compatibility, **ignored** | no |

These rules are not typed into the API by hand: the request schema is generated from `models/feature_metadata.json`, which `train.py` writes alongside the model, so the API and the model service always enforce the same ranges and categories. `GET /model-info` returns the same information.

### Validation behaviour

* **Numbers** must be JSON numbers (integers are fine). Strings such as `"3.5"`, booleans, `NaN` and infinity are rejected, as are values outside the valid range (e.g. GPA 4.5, attendance 101).
* **Categories** must match exactly (`"CS"`, not `"Computer Science"` or `"cs"`). Unknown categories are rejected, never silently treated as "other".
* **Optional inputs** (`Family_Income`, `Study_Hours_per_Day`, `Stress_Index`, `Parental_Education`) may be omitted or `null`. They are filled in exactly as during training (median / most frequent value) and listed in `imputed_inputs`. Every other input is required.
* **Gender** is never used. It is accepted (so older clients keep working), has no effect on the result, and is listed in `ignored_inputs`. The same applies to `Semester_GPA` and `CGPA`, which are still range-checked (0-4) if sent.
* **Unknown fields** are rejected, so a misspelling such as `Stress_index` is reported instead of the real field being silently imputed.
* **Query parameters**: an endpoint that takes none (`/`, `/model-info`, `/predict`, and every create, read-one, update and delete route of the database API) rejects any query parameter with 422 `extra_forbidden`, naming only the parameter, never its value (e.g. `POST /predict?debug=1`). List endpoints reject parameters they do not accept, and repeated ones, the same way.
* Values that are valid but outside the range seen in training (e.g. 80 minutes of travel time) are scored, with a warning in `input_warnings`.

Every problem in a request is reported at once, with HTTP 422 and one entry per field. Input values are not echoed back. Example:

```json
{
  "error": "invalid_input",
  "message": "The request has 2 invalid field(s).",
  "detail": [
    {"field": "GPA", "message": "Input should be less than or equal to 4.", "type": "less_than_equal"},
    {"field": "Department", "message": "Input should be 'Arts', 'Business', 'CS', 'Engineering' or 'Science'.", "type": "literal_error"}
  ]
}
```

Validation messages name the field and the rule (e.g. `GPA must be between 0 and 4.`), never the value that was sent.

When the model is unavailable, `/predict` returns 503 before the request body is checked, so even an invalid request gets 503 until the model is back.

Unexpected server errors return HTTP 500 with `{"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}`. The details and stack trace go to the server log only.

A path with no endpoint returns 404 `{"error": "not_found", "message": "No endpoint at this path (see /docs).", "detail": []}`, and a method a path does not support (e.g. `DELETE /assessments/{id}`) returns 405 `method_not_allowed` with an `Allow` header listing the supported methods, in the same body format.

---

## Example Request

```json
{
  "Age": 20,
  "Family_Income": 30000,
  "Study_Hours_per_Day": 4,
  "Attendance_Rate": 65,
  "Assignment_Delay_Days": 6,
  "Travel_Time_Minutes": 45,
  "Stress_Index": 8,
  "GPA": 1.5,
  "Internet_Access": "No",
  "Part_Time_Job": "No",
  "Scholarship": "No",
  "Semester": "Year 4",
  "Department": "CS",
  "Parental_Education": "Master"
}
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @request.json
```

## Example Response

Actual response from the running API (model v2.0.0) for the request above, with the factor and recommendation lists shortened to their first entries (the full response has 5 risk factors, 2 risk-reducing factors and 5 recommendations):

```json
{
  "risk_probability": 0.7602,
  "risk_percentage": 76.02,
  "risk_level": "High",
  "risk_factors": [
    {
      "factor": "GPA",
      "feature": "GPA",
      "effect": "increases risk",
      "direction": "below average",
      "importance": "moderate",
      "contribution": 0.9105,
      "detail": "GPA (1.5 on a 0-4 scale) is below the training average (2.31 on a 0-4 scale); lower values are associated with higher predicted risk."
    }
  ],
  "risk_reducing_factors": [
    {
      "factor": "Parent education: master's",
      "feature": "Parental_Education",
      "effect": "reduces risk",
      "direction": "Master",
      "importance": "weak",
      "contribution": -0.1271,
      "detail": "Parent education: master's: in the training data this group is associated with lower predicted risk than the average student."
    }
  ],
  "recommendations": [
    {
      "type": "academic_support",
      "factor": "GPA",
      "title": "Academic mentoring",
      "description": "Provide targeted academic mentoring and subject-specific support.",
      "priority": "High"
    }
  ],
  "relative_risk_percentile": 96.8,
  "risk_band_label": "High priority",
  "suggested_action": "Contact proactively: advisor outreach recommended.",
  "model_version": "2.0.0",
  "input_warnings": [],
  "imputed_inputs": [],
  "ignored_inputs": [],
  "interpretation_note": "risk_probability is the model's estimated dropout probability on a benchmark dataset of unverified provenance. relative_risk_percentile is a ranking against the reference students, not a probability. Neither is a decision about a student.",
  "explanation_note": "Factors describe how this student's inputs compare with the average training student and how the model associates them with risk. They are statistical associations, not causes."
}
```

The first six fields are the same as in the original API. `risk_level` is the capacity-based band (High = top 10% of reference scores, Medium = next 20%); `relative_risk_percentile` is a ranking, not a probability. Sending the original 17-field request (with `Gender`, `Semester_GPA` and `CGPA`) gives the identical result, except that `ignored_inputs` is `["CGPA", "Gender", "Semester_GPA"]`.

---

## Database (M3)

Student Root stores students, their risk-assessment history and advisor interventions in **PostgreSQL** (13 or later; verified with 17.12), using SQLAlchemy 2.0 and Alembic migrations. Stage 1 added the database layer, Stage 2 the [Student API](#student-api-stage-2), Stage 3 [risk assessments](#risk-assessments-stage-3) Stage 4 [interventions](#interventions-stage-4) and Stage 6 the advisor triage features ([student search, latest risk, dashboard summary](#dashboard-summary-stage-6)) used by the frontend. There is no authentication: use synthetic/demo data only. The prediction API keeps working with no database configured.

### Tables

```text
students ──< risk_assessments
    │               │  (optional link; ON DELETE SET NULL)
    └──────< interventions >┘
```

| Table | Key columns | Rules |
| ----- | ----------- | ----- |
| `students` | `id` (UUID), `student_code` (unique, indexed), `name`, `department`, `semester`, `enrollment_year`, `created_at`, `updated_at` | No blank code/name/department/semester; enrollment year 1900-2100. No Gender column. |
| `risk_assessments` | `id`, `student_id` → students, `model_version`, `risk_probability`, `relative_risk_percentile`, `risk_level`, `contributing_factors` (JSONB), `recommendations` (JSONB), `assessment_date` | Probability 0-1, percentile 0-100, level `High`/`Medium`/`Low`, JSON fields must be arrays. Indexed for a student's history (newest first) and for risk-level queues. |
| `interventions` | `id`, `student_id` → students, `assessment_id` → risk_assessments (optional), `intervention_type`, `description`, `assigned_to`, `status`, `priority`, `created_at`, `due_date`, `completed_at`, `outcome_notes` | Status `planned`/`in_progress`/`completed`/`cancelled` (default `planned`); priority `Critical`/`High`/`Medium`/`Low`; `completed_at` is set exactly when status is `completed`. |

All IDs are UUIDs (generated by Python, or by PostgreSQL's `gen_random_uuid()` for rows inserted directly). All timestamps are `TIMESTAMP WITH TIME ZONE`. In the database, deleting a student deletes their assessments and interventions (the Student API refuses such deletes, see below); deleting an assessment keeps its interventions and clears their link.

Code: `API/db/` (`database.py` engine/sessions/`get_db`, `models.py`, `schemas.py` Pydantic read views, `students.py` student queries, `assessments.py` assessment queries, `interventions.py` intervention queries and lifecycle rules); migrations: `migrations/versions/`.

<a id="lock-timeout"></a>**Lock timeout and busy data.** The API's database connections use `lock_timeout = 5s` (`LOCK_TIMEOUT_MS` in `API/db/database.py`): a statement that has waited 5 seconds for a row or table lock held by another transaction is cancelled. PostgreSQL errors that mean the data is temporarily busy, not that the database is down, get their own answer:

| SQLSTATE | PostgreSQL error | Response |
| -------- | ---------------- | -------- |
| `55P03` | lock not available (the lock timeout above) | 503 `database_busy`, `Retry-After` |
| `40P01` | deadlock detected (two transactions waited for each other; this one was aborted) | 503 `database_busy`, `Retry-After` |
| `40001` | serialization failure (a concurrent change invalidated the transaction; only possible at REPEATABLE READ or SERIALIZABLE, which the API does not use, but a database can be configured with a different default isolation level) | 503 `database_busy`, `Retry-After` |
| `57014` | statement cancelled (a `statement_timeout` an operator configured, or an administrator cancelling the query) | 503 `database_cancelled`, no `Retry-After` |
| anything else from the connection (unreachable, connection lost, server shut down, ...) | | 503 `database_unavailable` (unchanged) |

```json
{"error": "database_busy", "message": "The operation could not be completed because the data is temporarily busy. Nothing was changed; try again shortly.", "detail": []}
```

```json
{"error": "database_cancelled", "message": "The database cancelled the operation before it finished (for example, because it exceeded a configured time limit). Nothing was changed; try again later.", "detail": []}
```

The busy message does not say what caused the conflict: it may be another API request, a migration or manual maintenance. A statement cancellation is reported separately because it is not necessarily contention (a slow query, or an administrator's decision). In every case PostgreSQL rolls the transaction back, and each API request commits only once, at its end, so nothing was changed and the request can be repeated. `Retry-After` is advisory: it is the API's default lock timeout in whole seconds (`5`), and does not follow a `lock_timeout` an operator configured in PostgreSQL. The server logs busy and cancelled requests as a **WARNING** ("Database lock wait timed out", "Database deadlock detected", "Database serialization failure" or "Database statement cancelled", with the error class, SQLSTATE and route template; no traceback, SQL, parameters, driver message or data); a real outage stays `database_unavailable`, logged as an ERROR. Without the lock timeout, requests queued behind a stuck transaction would wait, each holding a connection, indefinitely. Alembic migrations use their own connections and are not limited.

**Monitoring.** Busy and cancelled requests are warnings, not errors, because a few are normal under concurrent use. Persistent lock contention (for example a stuck transaction holding a frequently used row) is still a partial outage for the affected data even though no ERROR is logged, so monitor the rate of `database_busy` and `database_cancelled` responses and of the "Database lock wait timed out" / "Database deadlock detected" / "Database statement cancelled" warnings, not only ERROR-level logs.

The timeout is set with `SET lock_timeout` on each new connection, so connection settings given in `DATABASE_URL` (e.g. `?options=-c statement_timeout=10000`) or in the `PGOPTIONS` environment variable are kept, and a `lock_timeout` configured there (or as a role/database default) is used instead of the 5 seconds. Behind a connection pooler in transaction mode (e.g. PgBouncer `pool_mode = transaction`), session settings like this are not reliable; configure `lock_timeout` on the database role there instead.

### Student API (Stage 2)

With `DATABASE_URL` configured and the migrations applied, the API manages student records. Code: `API/students.py` (routes), `API/db/students.py` (all database queries), `API/schemas.py` (request validation). The prediction endpoints do not use the database and keep working without it.

| Method and path | Purpose | Success | Errors |
| --------------- | ------- | ------- | ------ |
| `POST /students` | Create a student | 201 + `Location: /students/{id}` | 409, 422, 503 |
| `GET /students` | List students (paginated, filterable) | 200 | 422, 503 |
| `GET /students/{student_id}` | One student by UUID | 200 | 404, 422, 503 |
| `PATCH /students/{student_id}` | Change one or more fields | 200 | 404, 409, 422, 503 |
| `DELETE /students/{student_id}` | Delete a student with no history | 204 (no body) | 404, 409, 422, 503 |

**Fields** (all required on create; every field optional on `PATCH`, but at least one must be sent):

| Field | Rules |
| ----- | ----- |
| `student_code` | Leading and trailing ASCII whitespace (space, tab, newline, carriage return, form feed, vertical tab) is removed; no other character is trimmed. The rest must be 1-50 characters from this set only: `A-Z`, `a-z`, `0-9`, hyphen `-`, underscore `_`, slash `/`, period `.` (no internal spaces, no non-ASCII characters). The code is then converted to upper case, which is how it is stored and compared: `cs-2026-001` and `CS-2026-001` are the same code. Unique. |
| `name` | text, trimmed, 1-200 characters |
| `department` | text, trimmed, 1-100 characters; free text, no fixed list |
| `semester` | one of `Year 1`, `Year 2`, `Year 3`, `Year 4`: the categories the model's `Semester` input uses (`models/feature_metadata.json`) |
| `enrollment_year` | whole number 1900-2100 (the database constraint); strings such as `"2025"` are rejected |

What the `student_code` rule covers, and what it does not: because only the ASCII characters above are accepted, a code cannot contain Unicode look-alike letters (e.g. Cyrillic `А`), zero-width or other invisible characters, combining marks, or non-ASCII spaces. It does not treat different ASCII characters as equal: `0` and `O`, or `1`, `I` and `l` (before upper-casing), remain different codes. The rule is enforced by the API; the database itself only requires a unique, non-blank code, so rows written directly with SQL are not checked.

`name` and `department` accept any Unicode text and are normalised to Unicode NFC, so `é` typed as one character or as `e` + accent is stored, compared and filtered as the same text; the length limits apply to the normalised form. They keep invisible joiners (ZWJ/ZWNJ), which Indic scripts need. Text fields may not contain the NUL character (`\u0000`), which PostgreSQL cannot store. Unknown fields (for example `gender`) are rejected with 422; there is no Gender field. `null` is not accepted as a value on `PATCH`. `id`, `created_at` and `updated_at` are set by the server.

**Pagination and filters** (`GET /students`): `limit` (1-200, default 50), `offset` (0 to 9223372036854775807, PostgreSQL's largest integer; default 0), `department` and `semester` (exact match after trimming), `q` (search, see below), `risk_level` (band of the latest assessment: `High`, `Medium`, `Low`, or `not_assessed`); all may be combined. `sort=code` (default) orders by `student_code`, then `id`; `sort=risk` orders by the latest assessment's `risk_probability`, highest first, students never assessed last, then `student_code`, `id`, so pages are stable either way. `total` is the number of students matching the filters, not the page size. Unknown query parameters are rejected with 422, and so is a parameter given more than once (`?limit=5&limit=1`: 422 `duplicate_parameter`, on every list endpoint; otherwise only the last value would be used, silently).

**Deletion policy**: a student who has any risk assessment or intervention is **not deleted**; the API answers 409 and keeps everything. (The database itself would cascade the delete; the API refuses so history is never removed by accident.) The check locks the student's row, so a concurrent assessment insert cannot slip in between check and delete.

#### Examples (real responses from a local server with the migrated database; reformatted, data fictional)

Create:

```bash
curl -i -X POST http://127.0.0.1:8000/students -H "Content-Type: application/json" \
  -d '{"student_code": " DEMO-0001 ", "name": "Demo Student A", "department": "CS", "semester": "Year 2", "enrollment_year": 2025}'
```

```text
HTTP/1.1 201 Created
location: /students/5ed777cd-9fef-44fb-b318-2adcd464d0ec
```

```json
{"id": "5ed777cd-9fef-44fb-b318-2adcd464d0ec", "student_code": "DEMO-0001", "name": "Demo Student A",
 "department": "CS", "semester": "Year 2", "enrollment_year": 2025,
 "created_at": "2026-12-15T21:14:44.748280+05:30", "updated_at": "2026-12-15T21:14:44.748280+05:30"}
```

`GET /students/{id}` returns the same object. List (two CS students exist, page size 1):

```bash
curl "http://127.0.0.1:8000/students?department=CS&limit=1&offset=0"
```

```json
{"items": [{"id": "5ed777cd-9fef-44fb-b318-2adcd464d0ec", "student_code": "DEMO-0001", "name": "Demo Student A",
            "department": "CS", "semester": "Year 2", "enrollment_year": 2025,
            "created_at": "2026-12-15T21:14:44.748280+05:30", "updated_at": "2026-12-15T21:14:44.748280+05:30"}],
 "total": 2, "limit": 1, "offset": 0}
```

Partial update (only `semester` and `updated_at` change):

```bash
curl -X PATCH http://127.0.0.1:8000/students/5ed777cd-9fef-44fb-b318-2adcd464d0ec \
  -H "Content-Type: application/json" -d '{"semester": "Year 3"}'
```

```json
{"id": "5ed777cd-9fef-44fb-b318-2adcd464d0ec", "student_code": "DEMO-0001", "name": "Demo Student A",
 "department": "CS", "semester": "Year 3", "enrollment_year": 2025,
 "created_at": "2026-12-15T21:14:44.748280+05:30", "updated_at": "2026-12-15T21:14:45.362857+05:30"}
```

Delete: `curl -i -X DELETE http://127.0.0.1:8000/students/{id}` → `HTTP/1.1 204 No Content`.

#### Error responses

Every error uses the same body as the prediction API: `error` (machine-readable kind), `message` (for people) and `detail` (one entry per field). Submitted values and database messages are never included.

Duplicate `student_code` (409):

```json
{"error": "conflict", "message": "A student with this student_code already exists.",
 "detail": [{"field": "student_code", "message": "Already used by another student.", "type": "duplicate"}]}
```

Student with history (409, nothing deleted):

```json
{"error": "conflict",
 "message": "The student has 1 risk assessment(s) and 0 intervention(s). Deleting the student would delete that history, so the request was refused.",
 "detail": [{"field": "student_id", "message": "Student has related records.", "type": "has_history"}]}
```

Unknown id (404):

```json
{"error": "not_found", "message": "Student not found.",
 "detail": [{"field": "student_id", "message": "No student has this id.", "type": "not_found"}]}
```

Malformed id, e.g. `GET /students/123` (422):

```json
{"error": "invalid_input", "message": "The request has 1 invalid field(s).",
 "detail": [{"field": "student_id", "message": "Input should be a valid UUID, invalid length: expected length 32 for simple format, found 3.", "type": "uuid_parsing"}]}
```

Invalid fields (422; blank code, unknown semester, year out of range, unknown `gender` field):

```json
{"error": "invalid_input", "message": "The request has 4 invalid field(s).",
 "detail": [{"field": "student_code", "message": "String should have at least 1 character.", "type": "string_too_short"},
            {"field": "semester", "message": "Input should be 'Year 1', 'Year 2', 'Year 3' or 'Year 4'.", "type": "literal_error"},
            {"field": "enrollment_year", "message": "Input should be greater than or equal to 1900.", "type": "greater_than_equal"},
            {"field": "gender", "message": "Unknown field: not accepted by this endpoint (see /docs for accepted fields).", "type": "extra_forbidden"}]}
```

Empty `PATCH` body (422): `"detail": [{"field": null, "message": "Value error, Send at least one field to update.", "type": "value_error"}]`.

A value that passes validation but that PostgreSQL still rejects (a safety net; validation should prevent it): 422 `invalid_input`, message `A value in the request cannot be stored by the database.`, empty `detail`. If a student is deleted while a `PATCH` to it is in progress, the `PATCH` gets the 404 above.

Data temporarily busy (lock timeout, deadlock or serialization failure): 503 `database_busy` with `Retry-After`; a statement cancelled by a configured time limit or an administrator: 503 `database_cancelled`. In both cases nothing was changed and the request can be repeated; see [lock timeout and busy data](#lock-timeout).

Database not configured, unreachable, or migrations not applied (503, `"error": "database_unavailable"`; the cause is logged on the server, not returned; for missing tables the log says to run `alembic upgrade head`). Because the database session is opened before the body is validated, a request to a student endpoint gets this 503 even if its body is also invalid.

**Search** (`q`): 1-100 characters after trimming (NFC-normalised, no NUL). Matches students whose `student_code` or `name` contains the text, ignoring case; `%`, `_` and `\` are matched literally, not as wildcards.

**List items** carry two extra fields (the single-student responses do not): `latest_assessment` (the newest stored assessment's `id`, `risk_level`, `risk_probability`, `relative_risk_percentile`, `model_version` and `assessment_date`, or `null` if never assessed; factors and recommendations stay in `GET /assessments/{id}`) `open_interventions` (number with status `planned` or `in_progress`) and `open_intervention_advisors` (the distinct, sorted `assigned_to` values of those open interventions; empty when none is assigned).

### Risk assessments (Stage 3)

An **assessment** is the model's result for a stored student, saved as history. It is made from the same inputs, with the same validation and the same single model call, as `POST /predict`; the result is stored exactly as the model service returned it. Code: `POST /students/{student_id}/assess` in `API/main.py` (next to `/predict`), the history routes in `API/assessments.py`, all queries in `API/db/assessments.py`.

| Method and path | Purpose | Success | Errors |
| --------------- | ------- | ------- | ------ |
| `POST /students/{student_id}/assess` | Score the student and store the result | 201 + `Location: /assessments/{id}` | 404, 422, 500, 503 |
| `GET /students/{student_id}/assessments` | One student's history (paginated, filterable) | 200 | 404, 422, 503 |
| `GET /assessments` | All stored assessments (paginated, filterable) | 200 | 422, 503 |
| `GET /assessments/{assessment_id}` | One stored assessment | 200 | 404, 422, 503 |

**Creating an assessment.** The request body is the `POST /predict` body (same fields, ranges, categories, optional fields and imputation; see [Validation behaviour](#validation-behaviour)). The student comes only from the URL: the body cannot contain `student_id`, `risk_level` or any other unknown field. The API checks that the student exists *before* running the model (404, model not run), runs the model once, stores the result and commits; the response is sent only after the commit. If anything fails, nothing is stored and no prediction is returned. While an assessment is being made the student's row is locked against deletion (a concurrent `DELETE` waits, then is refused because the student now has history); edits to the student are not blocked. An assessment never creates an intervention.

**What is stored** (table `risk_assessments`): `model_version`, `risk_probability`, `relative_risk_percentile`, `risk_level`, `contributing_factors` (the factors that raised the risk followed by those that reduced it, each with its `effect`), `recommendations`, `assessment_date` (time of the insert, with time zone) and the `student_id`. The full set of submitted inputs is **not** stored, and neither are `risk_band_label`, `suggested_action`, `input_warnings`, `imputed_inputs` or `ignored_inputs` (they are in the creation response only).

**The factors contain some of the submitted values.** `contributing_factors` is the model's explanation stored unchanged, and it quotes the values submitted for the features it lists (up to five that raised the risk and five that reduced it): a numeric factor's `detail` states the value, e.g. `"Attendance (70%) is below the training average (81.76%); ..."`, and a categorical factor's `direction` is the submitted category, e.g. `"Master"` for parental education. These can include sensitive values such as family income or stress level. Values filled in by imputation are never listed as factors. Assessment responses do not include the student's name or department, but they are not free of personal information: treat them as student data. Because the API has no authentication yet, anyone who can reach it can read every assessment.

**Historical snapshots.** Every assessment is a new record; nothing in the API changes or deletes an assessment. Assessing a student again, even with identical inputs, adds a record and leaves the earlier ones unchanged. Each record keeps the `model_version` that produced it, so results from different model versions are never mixed up; factors and recommendations are returned in the shape that version produced.

**Probability vs. relative percentile.** They answer different questions and are stored separately:

* `risk_probability` (0-1) is the model's estimated probability of dropout for these inputs. The model was trained on a benchmark dataset of unverified provenance, so it is not validated for decisions about real students.
* `relative_risk_percentile` (0-100) is a **ranking**: the share of reference students the model scored at or below this student. It is not a probability. For example, the High example below has probability 0.7602 and percentile 96.8.
* `risk_level` is a **priority band** set by advisor capacity (see [Risk Levels](#risk-levels)), not a predicted or certain outcome. There is no yes/no dropout decision anywhere in the API.

Every assessment response carries an `assessment_note` that says this.

**History lists** (`GET /students/{id}/assessments`, `GET /assessments`): newest first (by `assessment_date`, then `id`, so the order is deterministic); `limit` (1-200, default 50) and `offset` (0 to 9223372036854775807, default 0); filters `risk_level` (`High`, `Medium`, `Low`) and `model_version` (exact match after trimming), which can be combined. `total` counts all matching assessments. Unknown or repeated query parameters are rejected with 422. Each item identifies the student by `student_id` and `student_code` only; names and other student details are not included.

#### Examples (real responses from a local server with the migrated database; data fictional)

Assess a stored student (the body is the `/predict` example request):

```bash
curl -i -X POST http://127.0.0.1:8000/students/7a49e84b-b671-483f-83d7-3387f1f4708d/assess \
  -H "Content-Type: application/json" \
  -d '{"Age": 20, "Family_Income": 30000, "Study_Hours_per_Day": 4, "Attendance_Rate": 65, "Assignment_Delay_Days": 6, "Travel_Time_Minutes": 45, "Stress_Index": 8, "GPA": 1.5, "Internet_Access": "No", "Part_Time_Job": "No", "Scholarship": "No", "Semester": "Year 4", "Department": "CS", "Parental_Education": "Master"}'
```

```text
HTTP/1.1 201 Created
location: /assessments/12bfecd2-7896-4c81-95ed-b2c5d2e76d55
```

The response is the `/predict` response plus four fields. To keep it short, the three lists are cut to their first entry here (the real response had 5 risk factors, 2 risk-reducing factors and 5 recommendations; see [Example Response](#example-response) for full lists):

```json
{
  "risk_probability": 0.7602,
  "risk_percentage": 76.02,
  "risk_level": "High",
  "risk_factors": [
    {"factor": "GPA", "feature": "GPA", "effect": "increases risk", "direction": "below average", "importance": "moderate", "contribution": 0.9105,
     "detail": "GPA (1.5 on a 0-4 scale) is below the training average (2.31 on a 0-4 scale); lower values are associated with higher predicted risk."}
  ],
  "risk_reducing_factors": [
    {"factor": "Parent education: master's", "feature": "Parental_Education", "effect": "reduces risk", "direction": "Master", "importance": "weak", "contribution": -0.1271,
     "detail": "Parent education: master's: in the training data this group is associated with lower predicted risk than the average student."}
  ],
  "recommendations": [
    {"type": "academic_support", "factor": "GPA", "title": "Academic mentoring", "description": "Provide targeted academic mentoring and subject-specific support.", "priority": "High"}
  ],
  "relative_risk_percentile": 96.8,
  "risk_band_label": "High priority",
  "suggested_action": "Contact proactively: advisor outreach recommended.",
  "model_version": "2.0.0",
  "input_warnings": [],
  "imputed_inputs": [],
  "ignored_inputs": [],
  "interpretation_note": "risk_probability is the model's estimated dropout probability on a benchmark dataset of unverified provenance. relative_risk_percentile is a ranking against the reference students, not a probability. Neither is a decision about a student.",
  "explanation_note": "Factors describe how this student's inputs compare with the average training student and how the model associates them with risk. They are statistical associations, not causes.",
  "assessment_id": "12bfecd2-7896-4c81-95ed-b2c5d2e76d55",
  "student_id": "7a49e84b-b671-483f-83d7-3387f1f4708d",
  "assessment_date": "2026-12-16T01:36:55.931462+05:30",
  "assessment_note": "A stored snapshot: the model's output for the inputs submitted at assessment_date, made with model_version. It is never changed afterwards; each new assessment is a new record. risk_probability is the model's estimated dropout probability (benchmark training data, not validated for decisions about real students); relative_risk_percentile ranks the student against the reference students and is not a probability. risk_level is a priority band based on advisor capacity, not a predicted or certain outcome."
}
```

The same student was then assessed again with different inputs (GPA 2.2, attendance 70, stress 6, 4 days' delay). Their history, newest first, one per page (the factor and recommendation lists, 7 and 5 entries, are cut to their first entry; `assessment_note` is the text above):

```bash
curl "http://127.0.0.1:8000/students/7a49e84b-b671-483f-83d7-3387f1f4708d/assessments?limit=1"
```

```json
{
  "items": [
    {"id": "8a539e1b-fba0-4761-9067-30f288a3467d", "student_id": "7a49e84b-b671-483f-83d7-3387f1f4708d", "student_code": "DEMO-0101",
     "model_version": "2.0.0", "risk_probability": 0.3832, "relative_risk_percentile": 77.5, "risk_level": "Medium",
     "contributing_factors": [{"detail": "Attendance (70%) is below the training average (81.76%); lower values are associated with higher predicted risk.", "effect": "increases risk", "factor": "Attendance", "feature": "Attendance_Rate", "direction": "below average", "importance": "moderate", "contribution": 0.3758}],
     "recommendations": [{"type": "attendance", "title": "Attendance intervention", "factor": "Attendance", "priority": "Medium", "description": "Follow up with the student to identify barriers to regular attendance."}],
     "assessment_date": "2026-12-16T01:36:56.285976+05:30"}
  ],
  "total": 2, "limit": 1, "offset": 0,
  "assessment_note": "A stored snapshot: ..."
}
```

`GET /assessments?risk_level=High` returned `total: 1` (the High assessment of `DEMO-0101`; the second student's only assessment was Low). `GET /assessments/{assessment_id}` returns one item in the same shape plus `assessment_note`.

Errors use the common body. Unknown student on `POST .../assess` or `GET .../assessments` (404; the model is not run):

```json
{"error": "not_found", "message": "Student not found.", "detail": [{"field": "student_id", "message": "No student has this id.", "type": "not_found"}]}
```

Unknown assessment (404):

```json
{"error": "not_found", "message": "Assessment not found.", "detail": [{"field": "assessment_id", "message": "No assessment has this id.", "type": "not_found"}]}
```

Invalid inputs, and an attempt to name a student in the body (422):

```json
{"error": "invalid_input", "message": "The request has 3 invalid field(s).",
 "detail": [{"field": "Attendance_Rate", "message": "Input should be less than or equal to 100.", "type": "less_than_equal"},
            {"field": "Internet_Access", "message": "Input should be 'No' or 'Yes'.", "type": "literal_error"},
            {"field": "student_id", "message": "Unknown field: not accepted by this endpoint (see /docs for accepted fields).", "type": "extra_forbidden"}]}
```

Deleting a student who has assessments is refused (409 `has_history`, see the deletion policy above). Model not loaded: 503 `model_unavailable` (checked before the database). Database not available: 503 `database_unavailable`; nothing is scored that could not be saved.

### Interventions (Stage 4)

> **Synthetic/demo data only.** There is no authentication yet: anyone who can reach the API can read, create and change every intervention. Do not put real student information into it and do not expose it as a real student-support system.

An **intervention** records an action an advisor plans or takes for one student, optionally linked to one of that student's risk assessments. Assessing a student never creates an intervention, and recording an intervention never changes an assessment. Code: routes in `API/interventions.py`, queries and lifecycle rules in `API/db/interventions.py`, schemas in `API/schemas.py`; the table and its constraints are the Stage 1 `interventions` table, unchanged (no migration).

| Method and path | Purpose | Success | Errors |
| --------------- | ------- | ------- | ------ |
| `POST /students/{student_id}/interventions` | Record an intervention for this student | 201 + `Location` | 404, 422, 503 |
| `GET /students/{student_id}/interventions` | One student's interventions (paginated, filterable) | 200 | 404, 422, 503 |
| `GET /interventions` | All interventions (paginated, filterable; also by `student_id`) | 200 | 422, 503 |
| `GET /interventions/{intervention_id}` | One intervention, including `outcome_notes` | 200 | 404, 422, 503 |
| `PATCH /interventions/{intervention_id}` | Change details, assign, schedule, record outcomes, complete or cancel | 200 | 404, 409, 422, 503 |

**Fields** (request bodies reject unknown fields, including `student_id`, `id`, `created_at` and `completed_at`):

| Field | Create | Rules |
| ----- | ------ | ----- |
| `intervention_type` | required | Free text label, 1-50 characters, one line, e.g. a recommendation `type` such as `academic_support`. |
| `description` | required | 1-2000 characters. |
| `priority` | required | `Critical`, `High`, `Medium` or `Low` (exact spelling). |
| `status` | optional | `planned` (default) or `in_progress`; see the lifecycle. |
| `assigned_to` | optional | The responsible advisor, free text label, 1-200 characters, one line (a synthetic advisor code in this demo). |
| `due_date` | optional | `YYYY-MM-DD`, 1900-01-01 to 2100-12-31. |
| `assessment_id` | optional | One of **this student's** assessments (see below). |
| `outcome_notes` | optional | 1-4000 characters; what happened. |

All text is trimmed of surrounding whitespace, stored in Unicode NFC form, must not contain the NUL character, and must contain at least one visible character (a letter, digit, punctuation mark or symbol), so a value made only of zero-width or other invisible characters counts as blank (422 `text_not_visible`). Characters that are invisible or change how text is displayed are refused (422 `text_characters`): control characters, formatting characters such as the zero-width space, byte order mark, soft hyphen and the bidirectional overrides that can make text display differently from how it is stored, private-use and unassigned code points, and Unicode line/paragraph separators. The two kinds of text differ:

* **Labels** (`intervention_type`, `assigned_to`) are single-line: no line breaks or tabs, and no space other than the ordinary space (a no-break or ideographic space looks the same but would not match the `assigned_to` filter). The zero-width (non-)joiner is not allowed in labels either. Non-ASCII letters are fine (`Ana Muñoz`, a name in Devanagari).
* **Long text** (`description`, `outcome_notes`) may contain line breaks and tabs, and the zero-width (non-)joiner, which some scripts and emoji sequences need, but not as the whole text.

These rules stop look-alike values but not every one: letters from different alphabets that look the same (Latin `A` and Cyrillic `А`) remain different values, so filter by `assigned_to` with the exact code that was stored. Error messages never repeat the submitted text. Student `name` and `department` (Stage 2) keep their own rules. On `PATCH`, send only the fields to change; `assigned_to`, `due_date`, `assessment_id` and `outcome_notes` may be set to `null` to clear them, the other fields may not. `id`, `student_id`, `created_at` and `completed_at` are always set by the server.

**Lifecycle.** The database requires `completed_at` to be set exactly when `status` is `completed`. The API keeps that true and keeps history:

```text
planned ──> in_progress ──> completed
   │             │
   │             └────────> cancelled
   ├──────────────────────> completed
   └──────────────────────> cancelled
```

* New interventions start as `planned` or `in_progress`; they cannot be created completed or cancelled (completion always goes through `PATCH`, so `completed_at` always comes from the server).
* Status moves forward only. `completed` and `cancelled` are **closed**: a closed intervention cannot be reopened or switched to the other closed status (409 `invalid_transition`; create a new intervention instead). This keeps the completion record rather than clearing `completed_at`.
* Completing sets `completed_at` to the database server's time of that update. Cancelling leaves it `null`. Sending the current status again is not a transition and does not change `completed_at`.
* On a closed intervention only `outcome_notes` can still be changed (corrected, not removed); any other change is refused with 409 `intervention_closed`. A field sent with the value it already has is not a change, so a client may send the whole intervention back.
* Concurrent updates of the same intervention are applied one after the other (the row is locked), so a cancel arriving while another request completes it is refused instead of overwriting the completion. A request never waits more than 5 seconds for such a lock (see [lock timeout](#lock-timeout)).

**Optional assessment link.** An intervention can exist without an assessment. If `assessment_id` is sent (on create or `PATCH`), it must be an assessment of the student the intervention belongs to; the database's foreign key only checks that the assessment exists, so the API checks ownership. An assessment of another student and an assessment that does not exist get the **same** 422 answer (`assessment_not_for_student`), so the response does not reveal whether another student's assessment id exists. The student in the URL cannot be overridden by the body.

**Lists, filters and pagination.** Lists are ordered newest first by `created_at` (the time of each insert), then `id`, so the order is deterministic. Parameters: `limit` (1-200, default 50), `offset`, `status`, `priority`, `assigned_to` (exact match after trimming, case-sensitive), `due_from` and `due_to` (inclusive dates; interventions without a due date never match them), `state` (`open` = planned or in progress, `closed` = completed or cancelled, `overdue` = open with a `due_date` before the database server's current date), `sort` (`created`, the default order above, or `due`: earliest due date first, undated last, then newest first) and, on `GET /interventions` only, `student_id`. Unknown parameters, and a parameter given more than once (`?status=completed&status=planned`), are rejected (422). `total` is the number of matches on all pages.

*Pagination with concurrent writes* (this applies to every list in the API): `limit`/`offset` pages are computed when each page is requested. If records are added or changed between two requests, a record can move from one page to the next, so it can appear twice or be skipped, and `total` can differ between pages. `total` and `items` are also read by two separate queries, so a write in between can make them disagree slightly. For a consistent snapshot, read all pages quickly or narrow the filters; keyset pagination would remove this and is not implemented.

**Privacy.** List items identify the student by `student_id` and `student_code` only: no name, department, model inputs or assessment content, and **no `outcome_notes`** (lists say `has_outcome_notes`; the notes are only in the single-intervention responses). The application never logs request bodies, notes or descriptions; database errors are logged as a summary with the route template (e.g. `PATCH /interventions/{intervention_id}`), never with the failing row or the concrete id. Validation errors do not echo submitted values. Two limits remain: Uvicorn's **access log** records each request line, including ids in the path and query parameters such as `assigned_to=...` (run Uvicorn with `--no-access-log` if that matters), and free-text fields can contain whatever an advisor types, so treat every intervention response as student data.

#### Examples (real responses from a local server with the migrated database; data fictional)

Two students were created (`DEMO-0201`, `DEMO-0202`) and `DEMO-0201` was assessed (High). Recording an intervention linked to that assessment:

```bash
curl -X POST "http://127.0.0.1:8000/students/541944c6-c095-4686-aa6a-93d4ab9a2ffc/interventions" -H "Content-Type: application/json" \
  -d '{"intervention_type": "academic_support", "description": "Weekly mentoring session on study planning.", "priority": "High", "assigned_to": "ADVISOR-01", "due_date": "2027-01-15", "assessment_id": "67188e8f-1abb-495d-942c-10347b300692"}'
```

`201 Created`, `Location: /interventions/cd5a565a-9a13-4d8f-a0a5-91cd6c43dd71`:

```json
{"id": "cd5a565a-9a13-4d8f-a0a5-91cd6c43dd71", "student_id": "541944c6-c095-4686-aa6a-93d4ab9a2ffc", "student_code": "DEMO-0201", "assessment_id": "67188e8f-1abb-495d-942c-10347b300692", "intervention_type": "academic_support", "description": "Weekly mentoring session on study planning.", "assigned_to": "ADVISOR-01", "status": "planned", "priority": "High", "created_at": "2026-12-19T12:49:29.384108+05:30", "due_date": "2027-01-15", "completed_at": null, "has_outcome_notes": false, "outcome_notes": null}
```

A second intervention without an assessment (`status: in_progress`, `assigned_to: ADVISOR-02`) was recorded the same way. Linking `DEMO-0201`'s assessment to an intervention of `DEMO-0202` is refused (422; the same body is returned for an assessment id that does not exist):

```json
{"error": "invalid_input", "message": "The request has 1 invalid field(s).", "detail": [{"field": "assessment_id", "message": "No assessment with this id belongs to this student.", "type": "assessment_not_for_student"}]}
```

Starting and completing the first intervention, recording the outcome (`PATCH /interventions/cd5a565a-9a13-4d8f-a0a5-91cd6c43dd71` with `{"status": "in_progress"}`, then):

```json
{"status": "completed", "outcome_notes": "Student attended three sessions; study plan agreed."}
```

```json
{"id": "cd5a565a-9a13-4d8f-a0a5-91cd6c43dd71", "student_id": "541944c6-c095-4686-aa6a-93d4ab9a2ffc", "student_code": "DEMO-0201", "assessment_id": "67188e8f-1abb-495d-942c-10347b300692", "intervention_type": "academic_support", "description": "Weekly mentoring session on study planning.", "assigned_to": "ADVISOR-01", "status": "completed", "priority": "High", "created_at": "2026-12-19T12:49:29.384108+05:30", "due_date": "2027-01-15", "completed_at": "2026-12-19T12:49:29.647513+05:30", "has_outcome_notes": true, "outcome_notes": "Student attended three sessions; study plan agreed."}
```

Trying to reopen it (`{"status": "planned"}`), 409:

```json
{"error": "conflict", "message": "Cannot change status from completed to planned. A completed intervention is closed and cannot be reopened; create a new intervention instead.", "detail": [{"field": "status", "message": "Status change not allowed.", "type": "invalid_transition"}]}
```

Changing its description after completion (`{"description": "changed"}`), 409:

```json
{"error": "conflict", "message": "The intervention is completed: only outcome_notes can be changed (and not removed).", "detail": [{"field": "description", "message": "Cannot be changed on a closed intervention.", "type": "intervention_closed"}]}
```

Correcting the outcome notes afterwards is allowed (200; `completed_at` stays `2026-12-19T12:49:29.647513+05:30`). The second intervention was cancelled with `{"status": "cancelled", "outcome_notes": "Replaced by a joint meeting."}` (200, `completed_at: null`); completing it afterwards is refused:

```json
{"error": "conflict", "message": "Cannot change status from cancelled to completed. A cancelled intervention is closed and cannot be reopened; create a new intervention instead.", "detail": [{"field": "status", "message": "Status change not allowed.", "type": "invalid_transition"}]}
```

The student's interventions, newest first, as listed right after both were recorded (before the status changes above) (`GET /students/541944c6-c095-4686-aa6a-93d4ab9a2ffc/interventions`; no names and no outcome notes in lists):

```json
{"items": [
   {"id": "676e6b8f-e29a-4160-8f66-b9c584ea655b", "student_id": "541944c6-c095-4686-aa6a-93d4ab9a2ffc", "student_code": "DEMO-0201", "assessment_id": null, "intervention_type": "attendance_support", "description": "Check in about attendance.", "assigned_to": "ADVISOR-02", "status": "in_progress", "priority": "Medium", "created_at": "2026-12-19T12:49:29.436799+05:30", "due_date": null, "completed_at": null, "has_outcome_notes": false},
   {"id": "cd5a565a-9a13-4d8f-a0a5-91cd6c43dd71", "student_id": "541944c6-c095-4686-aa6a-93d4ab9a2ffc", "student_code": "DEMO-0201", "assessment_id": "67188e8f-1abb-495d-942c-10347b300692", "intervention_type": "academic_support", "description": "Weekly mentoring session on study planning.", "assigned_to": "ADVISOR-01", "status": "planned", "priority": "High", "created_at": "2026-12-19T12:49:29.384108+05:30", "due_date": "2027-01-15", "completed_at": null, "has_outcome_notes": false}
 ],
 "total": 2, "limit": 50, "offset": 0}
```

Filters on the same data: `?status=completed` → `total: 1`; `?due_from=2027-01-01&due_to=2027-01-31` → `total: 1`; `?student_id=<DEMO-0202's id>` → `total: 0`; `?limit=1&offset=1` → the older intervention, `total: 2`.

Invalid priority (422):

```json
{"error": "invalid_input", "message": "The request has 1 invalid field(s).", "detail": [{"field": "priority", "message": "Input should be 'Critical', 'High', 'Medium' or 'Low'.", "type": "literal_error"}]}
```

Blank description and a client-supplied `completed_at` (422):

```json
{"error": "invalid_input", "message": "The request has 2 invalid field(s).", "detail": [{"field": "description", "message": "String should have at least 1 character.", "type": "string_too_short"}, {"field": "completed_at", "message": "Unknown field: not accepted by this endpoint (see /docs for accepted fields).", "type": "extra_forbidden"}]}
```

Unknown intervention (404):

```json
{"error": "not_found", "message": "Intervention not found.", "detail": [{"field": "intervention_id", "message": "No intervention has this id.", "type": "not_found"}]}
```

An unknown student gives the usual 404 `Student not found.` Deleting `DEMO-0201` afterwards was refused (409 `has_history`): "The student has 1 risk assessment(s) and 2 intervention(s). Deleting the student would delete that history, so the request was refused."

### Dashboard summary (Stage 6)

`GET /dashboard/summary` returns counts for the advisor dashboard, and nothing that identifies a student (code in `API/dashboard.py` and `API/db/dashboard.py`):

```json
{"total_students": 3, "assessed_students": 2,
 "latest_risk_levels": {"High": 1, "Medium": 0, "Low": 1, "not_assessed": 1},
 "total_assessments": 3,
 "interventions_by_status": {"planned": 2, "in_progress": 1, "completed": 0, "cancelled": 1},
 "open_interventions": 3, "overdue_interventions": 2, "unassigned_open_interventions": 2,
 "open_interventions_by_priority": {"Critical": 1, "High": 1, "Medium": 0, "Low": 1},
 "generated_at": "2026-12-20T10:15:02.114+05:30"}
```

`latest_risk_levels` counts each student once, by the band of their newest assessment; bands are advisor-capacity priority bands, not outcomes. `overdue_interventions` counts open interventions whose `due_date` is before the database server's current date. The figures come from separate queries, so a concurrent write can make them disagree slightly. The priority queue of students is `GET /students?sort=risk` (paginated, filterable).

### 1. Install PostgreSQL and create the databases

Install PostgreSQL 13+ (e.g. on Windows `winget install PostgreSQL.PostgreSQL.17`, or the installer from postgresql.org). Then create a user and two databases, one for the application and a **separate, disposable** one for the integration tests:

```bash
psql -U postgres -c "CREATE ROLE student_root LOGIN PASSWORD '<choose-a-password>';"
createdb -U postgres -O student_root student_root_dev
createdb -U postgres -O student_root student_root_test
```

### 2. Configure the connection

Copy `ML/.env.example` to `ML/.env` and replace the placeholders (`ML/.env` is gitignored; never commit credentials):

```text
DATABASE_URL=postgresql+psycopg://student_root:<password>@localhost:5432/student_root_dev
TEST_DATABASE_URL=postgresql+psycopg://student_root:<password>@localhost:5432/student_root_test
```

Variables set in the environment take precedence over `ML/.env`. Only PostgreSQL URLs are accepted (`postgresql://` and `postgres://` are switched to the psycopg 3 driver automatically). Nothing connects until the database is first used.

### 3. Create the tables (migrations)

The schema is created **only** by Alembic migrations, never by `create_all()`. From `ML/` (or add `-c ML/alembic.ini` from the repository root):

```bash
alembic upgrade head      # create / update the schema
alembic current           # show the applied revision
alembic check             # confirm models and database agree
alembic downgrade -1      # undo the last migration (base = drop everything; deletes data)
alembic upgrade head --sql  # print the SQL without connecting
```

After changing `API/db/models.py`, create a migration and **review it before applying**:

```bash
alembic revision --autogenerate -m "describe the change"
```

### 4. Database tests

```bash
python -m pytest ML/tests                 # everything; PostgreSQL tests run if TEST_DATABASE_URL is set
python -m pytest ML/tests -m postgres     # only the PostgreSQL integration tests
python -m pytest ML/tests -m "not postgres"
```

* `tests/test_db_models.py` needs no server: model definitions, constraints, configuration, session lifecycle, Pydantic views, migration script.
* `tests/test_db_postgres.py` needs PostgreSQL: it **drops and rebuilds the schema** of `TEST_DATABASE_URL` with the migrations (the database name must contain `test`), runs upgrade/downgrade cycles, checks that models and migrated schema match, and checks that PostgreSQL enforces every constraint, foreign key, cascade and default. Each data test runs in a rolled-back transaction.
* `tests/test_students_api.py` needs no server: Student request validation (including every Unicode and ASCII character the `student_code` rule must reject), invalid UUIDs, error format, database-error logging without driver text, 503 when the database is missing or unreachable, and that prediction works without a database.
* `tests/test_students_postgres.py` needs PostgreSQL: create, retrieve, list, pagination, filters, full and partial update (including one racing a delete), duplicate codes (including upper/lower case variants), rejection of Unicode look-alike codes, 404s, that deletes are committed, that a real constraint violation and a lock timeout are logged without student data, the deletion policy (including a concurrent insert), rollback after failures, and that every database connection is returned to the pool. Test rows that must be committed use the `PGTEST-` prefix and are removed afterwards.
* `tests/test_assessments_api.py` needs no server: assessment input validation (the model is not run and the database not touched for invalid requests), the body cannot name a student or set results, history parameters, 503 when the model or the database is unavailable, and the response contract (no dropout decision field).
* `tests/test_assessments_postgres.py` needs PostgreSQL: creation from the real model (exactly one model call, same result as `/predict`), stored fields equal to the returned result, imputed optional inputs, 404s, new records for every assessment with earlier ones unchanged, newest-first order, pagination, risk-level and model-version filters, assessments staying with their own student, no interventions created, rollback when the insert fails (nothing stored, nothing returned, logged without data), the delete-vs-assessment lock, and connection cleanup.
* `tests/test_interventions_api.py` needs no server: intervention request validation (required fields, blank and over-long text, NUL, invisible, control and formatting characters (and that ordinary non-ASCII, multi-line and emoji text is still accepted), priority and status values, date format and range, unknown fields such as `student_id` or `completed_at`), errors that do not echo submitted text, list parameters, 503 when the database is unavailable, and that list items carry no names or notes.
* `tests/test_interventions_postgres.py` needs PostgreSQL: create, read, list, update, assign and schedule; completing (server-set `completed_at`), cancelling, refused transitions and edits of closed interventions, unchanged fields accepted as no-ops; optional assessment link, rejection of another student's assessment on create and update (same answer as a missing one); newest-first order, pagination and every filter; duplicates as separate records; the database's own `completed_at` rule; that student and assessment endpoints still work; rollback of a failed insert and update, logged without the submitted text; row locking between concurrent status changes; the delete-vs-new-intervention lock; and connection cleanup; the API engine's 5-second lock timeout (and none for migrations), which keeps connection options from `DATABASE_URL` and `PGOPTIONS`, respects a configured timeout and survives the pool's rollback, and that a request behind a held lock gets 503 instead of waiting; real PostgreSQL deadlock (40P01), serialization failure (40001, at REPEATABLE READ), statement timeout (57014) and terminated connection, each checked for status, error code, `Retry-After`, log level, no sensitive details, and no partial write.
* `tests/test_dashboard_postgres.py` needs PostgreSQL: student search (code or name, case-insensitive, wildcards literal, combined with filters and pagination, invalid values 422 without echo), the latest-risk filter (latest assessment only, `not_assessed`), `sort=risk` order, the `latest_assessment`, `open_interventions` and `open_intervention_advisors` list fields, the intervention `state` filter (open/closed/overdue) and `sort=due` order, and the dashboard summary counts (empty database, latest band per student, overdue/unassigned/priority counts, no student details in the response).
* `tests/test_api_contract.py` needs no server: rules for the whole API, checked on every route listed in OpenAPI: unknown query parameters are rejected (422, names only) and reported together with body errors, an unavailable model still answers 503 first, a path with no endpoint (404) and an unsupported method (405, with a complete `Allow` header) get the standard error body, and `/docs` states that the API is demo-only, unauthenticated, and that CORS is not access control.
* Repeated query parameters are checked for every list endpoint (students, assessments, interventions) in `tests/test_interventions_api.py`.
* If `TEST_DATABASE_URL` is not set, those tests are **skipped and reported as not run**; if it is set but the server is unreachable, they **fail**. SQLite is never used as a substitute.

### 5. Deployment recommendation: PostgreSQL's own log

The application keeps database error text out of **its** log, but the PostgreSQL server writes its own log, and by default an error there includes the `DETAIL` line, which can contain a whole row (for example a student's code and name after a constraint violation). For any deployment holding real student data, set in `postgresql.conf` (or with `ALTER SYSTEM`):

```text
log_error_verbosity = terse
```

`terse` leaves out the `DETAIL`, `HINT`, `QUERY` and `CONTEXT` parts of logged errors. This is a server setting; the application does not change it. Also restrict who can read the server's log files.

---

## Installation

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

Make sure you are in the project root directory and run:

```bash
pip install -r ML/requirements.txt
```

There are two requirements files, both with exact (pinned) versions:

| File | Use it for | Contains |
| ---- | ---------- | -------- |
| `ML/requirements.txt` | running the API, `train.py` and migrations | scikit-learn, pandas, numpy, joblib, FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic, psycopg, python-dotenv |
| `ML/requirements-dev.txt` | notebooks, model comparison, tests | everything above + Jupyter, matplotlib, seaborn, XGBoost, SHAP, pytest, httpx |

```bash
pip install -r ML/requirements-dev.txt
```

The versions were verified with **Python 3.14**. `scikit-learn` must stay at the pinned version (1.9.0): the saved model file can only be loaded reliably by the version that created it.

---

## Running the Project

After installing the dependencies, from the project root:

```bash
uvicorn ML.API.main:app --reload
```

Then open the Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Use `POST /predict` to send student data and receive the complete risk assessment, and `GET /model-info` to see which inputs and values are accepted. See [API](#api) for details.

The Student Root frontend (React), seeding of the fictional sample workspace and deployment steps are described in the [repository README](../README.md).

---

## Architecture

```text
Frontend
   ↓
FastAPI /predict  (validation from feature_metadata.json, CORS, errors)
   ↓
student_risk.py   (validates and scores once via model_service.py)
   ├── predict.py
   ├── Explain_model.py
   └── recommendation.py
   ↓
JSON Response
   ↓
Frontend
```

### In Short

```text
Input Student Data
        ↓
    Prediction
        ↓
  Risk Probability
        ↓
    Risk Level
        ↓
   Explanation
        ↓
 Recommendations
        ↓
   JSON Response
```

The ML backend therefore acts as the bridge between the student data and the frontend's student risk dashboard.
