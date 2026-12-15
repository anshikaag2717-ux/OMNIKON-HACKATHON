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
│   └── main.py               FastAPI application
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

Contains the FastAPI application.

It:

* Exposes `POST /predict`
* Validates student input using Pydantic
* Calls `student_risk.assess_student()`
* Returns the complete assessment as JSON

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

The tests check reproducibility (data split, live model, archived original), that Gender is absent and has no effect, prediction consistency, calibration, risk bands, explanation directions, input validation, and that `/predict` still works.

---

## API

The backend runs as a FastAPI application.

### Start the API

From the project root:

```bash
uvicorn ML.API.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

### Swagger Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

Swagger can be used to test the prediction API directly.

### Endpoint

```text
POST /predict
```

---

## Example Request

```json
{
  "Age": 20,
  "Family_Income": 30000,
  "Study_Hours_per_Day": 4,
  "Attendance_Rate": 65,
  "Assignment_Delay_Days": 6,
  "Travel_Time_Minutes": 80,
  "Stress_Index": 8,
  "GPA": 1.5,
  "Semester_GPA": 1.8,
  "CGPA": 2.0,
  "Gender": "Male",
  "Internet_Access": "No",
  "Part_Time_Job": "No",
  "Scholarship": "No",
  "Semester": "Year 4",
  "Department": "CS",
  "Parental_Education": "Master"
}
```

## Example Response

Actual response from model v2.0.0 for the request above (lists shortened to their first entries):

```json
{
  "risk_probability": 0.8199,
  "risk_percentage": 81.99,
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
  "relative_risk_percentile": 98.6,
  "risk_band_label": "High priority",
  "suggested_action": "Contact proactively: advisor outreach recommended.",
  "model_version": "2.0.0",
  "input_warnings": [
    "Travel_Time_Minutes=80 is outside the training data range (5-74.9); the prediction is an extrapolation"
  ],
  "imputed_inputs": [],
  "interpretation_note": "risk_probability is the model's estimated dropout probability on a benchmark dataset of unverified provenance. relative_risk_percentile is a ranking against the reference students, not a probability. Neither is a decision about a student.",
  "explanation_note": "Factors describe how this student's inputs compare with the average training student and how the model associates them with risk. They are statistical associations, not causes."
}
```

The first six fields are the same as before M1; the rest were added. `Gender` is still accepted in the request but is ignored by the model.

> **Known gap (planned for M2):** the API route does not yet turn invalid model inputs into a 422 response. A request that passes the API's type checks but uses an unknown category (e.g. `"Department": "Computer Science"`) currently returns HTTP 500.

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
| `ML/requirements.txt` | running the API and `train.py` | scikit-learn, pandas, numpy, joblib, FastAPI, Uvicorn, Pydantic |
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

Use:

```text
POST /predict
```

to send student data and receive the complete risk assessment.

---

## Architecture

```text
Frontend
   ↓
FastAPI /predict
   ↓
student_risk.py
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
