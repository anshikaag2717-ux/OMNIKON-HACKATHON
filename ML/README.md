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
│   ├── schemas.py            request/response schemas (generated from feature metadata)
│   ├── config.py             settings from environment variables (CORS origins, log level), logging setup
│   ├── model_state.py        keeps the loaded model; retries failed loads at most every 30 s
│   └── db/                   database layer (M3): connection, models, Pydantic read views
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

* Exposes `GET /`, `GET /model-info` and `POST /predict`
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

The backend runs as a FastAPI application (`ML/API/`). It loads the model once at startup and exposes three endpoints.

### Configuration

| Environment variable | Default | Meaning |
| -------------------- | ------- | ------- |
| `STUDENT_ROOT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins allowed to call the API (CORS). The default is the local Vite dev server only. Setting the variable **replaces** the default list. `*` (any origin) works only if you set it explicitly; it is logged as a warning and should not be used in production. A malformed value (e.g. `localhost:5173` without `http://`) stops the server at startup. |
| `STUDENT_ROOT_LOG_LEVEL` | `INFO` | Level for the application's own log messages: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. An unknown value stops the server at startup. Uvicorn's own messages (access log, startup banner) are controlled by Uvicorn, e.g. `--log-level`. |

Only `GET` and `POST` with a `Content-Type` header are allowed cross-origin, and no cookies/credentials are used (there is no authentication yet).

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

Unexpected errors are logged with their full traceback (logger `student_root.api`); clients only ever receive the generic error body. Student input values are not written to the log. The application's loggers do not pass records on to the root logger, so each message appears once even if another log configuration is added.

### Endpoints

| Method and path | Purpose | Responses |
| --------------- | ------- | --------- |
| `GET /` | Health check: is the API up, is the model loaded, which version | 200, or 503 if the model is not loaded |
| `GET /model-info` | Model version, every input with its valid range/categories and whether it is required, ignored fields, risk-band definitions and cut-offs, and the evaluation figures recorded in `reports/evaluation_report.json` (test ROC-AUC, Brier score, band dropout rates, baselines; `null` if the report is unavailable). The exact structure is the `ModelInfoResponse` schema at `/docs` | 200, 503 |
| `POST /predict` | Risk assessment for one student | 200, 422, 500, 503 |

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

Student Root stores students, their risk-assessment history and advisor interventions in **PostgreSQL** (13 or later; verified with 17.12), using SQLAlchemy 2.0 and Alembic migrations. Stage 1 adds the database layer only: the API has **no database endpoints yet**, and the prediction API keeps working with no database configured.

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

All IDs are UUIDs (generated by Python, or by PostgreSQL's `gen_random_uuid()` for rows inserted directly). All timestamps are `TIMESTAMP WITH TIME ZONE`. Deleting a student deletes their assessments and interventions; deleting an assessment keeps its interventions and clears their link.

Code: `API/db/` (`database.py` engine/sessions/`get_db`, `models.py`, `schemas.py` Pydantic read views); migrations: `migrations/versions/`.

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
* If `TEST_DATABASE_URL` is not set, those tests are **skipped and reported as not run**; if it is set but the server is unreachable, they **fail**. SQLite is never used as a substitute.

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
