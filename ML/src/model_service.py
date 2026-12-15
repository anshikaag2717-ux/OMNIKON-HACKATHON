"""
Model service: the single place where the saved model and its metadata are
loaded, inputs are validated, students are scored, and scores are explained.

Artifacts (written by ML/train.py, read here):
    models/dropout_model.joblib   fitted pipeline (preprocessing + Logistic Regression)
    models/feature_metadata.json  inputs, valid values, training statistics, labels
    models/risk_bands.json        risk-band cut-offs and the percentile reference

Because preprocessing is inside the saved pipeline, prediction applies exactly
the same imputation, scaling and encoding as training.
"""

import json
import math
from functools import lru_cache
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ML_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ML_DIR / "models"

MODEL_PATH = MODELS_DIR / "dropout_model.joblib"
METADATA_PATH = MODELS_DIR / "feature_metadata.json"
RISK_BANDS_PATH = MODELS_DIR / "risk_bands.json"

# Contributions smaller than this (in log-odds) are not shown as factors.
MIN_CONTRIBUTION = 0.05

PROBABILITY_NOTE = (
    "risk_probability is the model's estimated dropout probability on a benchmark "
    "dataset of unverified provenance. relative_risk_percentile is a ranking "
    "against the reference students, not a probability. Neither is a decision "
    "about a student."
)

EXPLANATION_NOTE = (
    "Factors describe how this student's inputs compare with the average training "
    "student and how the model associates them with risk. They are statistical "
    "associations, not causes."
)


class InvalidStudentData(ValueError):
    """Raised when student data cannot be scored. ``errors`` lists every problem found."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("Invalid student data: " + "; ".join(self.errors))


# ============================================================
# ARTIFACTS
# ============================================================

class Artifacts:
    """Loaded model plus metadata, with lookup tables for explanations."""

    def __init__(self, model, metadata, risk_bands):
        self.model = model
        self.metadata = metadata
        self.risk_bands = risk_bands

        self.inputs = list(metadata["model_inputs"])
        self.numeric = {f["name"]: f for f in metadata["numeric_features"]}
        self.categorical = {f["name"]: f for f in metadata["categorical_features"]}
        self.bands = risk_bands["bands"]
        self.percentile_reference = np.asarray(risk_bands["percentile_reference"], dtype=float)

        fitted_inputs = list(getattr(model, "feature_names_in_", []))
        if fitted_inputs != self.inputs:
            raise RuntimeError(
                f"Model inputs {fitted_inputs} do not match feature_metadata.json {self.inputs}; "
                "the artifacts are from different training runs."
            )
        if metadata["model_version"] != risk_bands["model_version"]:
            raise RuntimeError("feature_metadata.json and risk_bands.json are from different model versions.")

        names = model.named_steps["preprocessor"].get_feature_names_out()
        coefs = model.named_steps["classifier"].coef_[0]
        self.coefficients = dict(zip(names, coefs))
        self.intercept = float(model.named_steps["classifier"].intercept_[0])

    @property
    def version(self):
        return self.metadata["model_version"]


@lru_cache(maxsize=1)
def load_artifacts():
    """Load the live artifacts once per process."""

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    risk_bands = json.loads(RISK_BANDS_PATH.read_text(encoding="utf-8"))

    return Artifacts(model, metadata, risk_bands)


# ============================================================
# VALIDATION
# ============================================================

def _is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def validate_student(student_data, artifacts=None):
    """
    Check student data against the model's feature metadata.

    Returns (clean_row, warnings, imputed) where clean_row holds exactly the
    model inputs (missing allowed values as NaN/None for the pipeline to
    impute). Raises InvalidStudentData listing every problem.

    Rules:
      * numeric inputs must be real numbers (not booleans or strings) within
        the feature's valid range; values outside the training range are
        accepted with a warning;
      * categorical inputs must be one of the categories seen in training
        (exact spelling);
      * a value may be missing (absent or null) only if the training data had
        missing values for that feature; it is then imputed;
      * fields the model does not use (e.g. Gender) are ignored.
    """

    artifacts = artifacts or load_artifacts()

    if not isinstance(student_data, dict):
        raise InvalidStudentData([f"student data must be a dictionary, got {type(student_data).__name__}"])

    errors, warnings, imputed, row = [], [], [], {}

    for name in artifacts.inputs:
        value = student_data.get(name)

        if name in artifacts.numeric:
            meta = artifacts.numeric[name]

            if _is_missing(value):
                if meta["missing_allowed"]:
                    row[name] = np.nan
                    imputed.append(name)
                else:
                    errors.append(f"{name} is required")
                continue

            if isinstance(value, bool) or not isinstance(value, Real):
                errors.append(f"{name} must be a number, got {value!r}")
                continue

            value = float(value)
            if not math.isfinite(value):
                errors.append(f"{name} must be a finite number")
                continue

            low, high = meta["valid_range"]
            if not low <= value <= high:
                errors.append(f"{name} must be between {low} and {high}, got {value:g}")
                continue

            t_low, t_high = meta["training_range"]
            if not t_low <= value <= t_high:
                warnings.append(
                    f"{name}={value:g} is outside the training data range ({t_low:g}-{t_high:g}); "
                    "the prediction is an extrapolation"
                )

            row[name] = value

        else:
            meta = artifacts.categorical[name]

            if _is_missing(value):
                if meta["missing_allowed"]:
                    # NaN, not None: the pipeline's imputer (like the training data)
                    # only treats NaN as missing in categorical columns.
                    row[name] = np.nan
                    imputed.append(name)
                else:
                    errors.append(f"{name} is required")
                continue

            if not isinstance(value, str) or value not in meta["categories"]:
                errors.append(f"{name} must be one of {meta['categories']}, got {value!r}")
                continue

            row[name] = value

    if errors:
        raise InvalidStudentData(errors)

    return row, warnings, imputed


# ============================================================
# SCORING
# ============================================================

def _frame(row, artifacts):
    return pd.DataFrame([row], columns=artifacts.inputs)


def relative_percentile(score, artifacts=None):
    """Share (0-100) of reference students whose score is lower than or equal to ``score``."""

    artifacts = artifacts or load_artifacts()
    reference = artifacts.percentile_reference
    rank = int(np.searchsorted(reference, score, side="right"))

    return round(100.0 * rank / len(reference), 1)


def risk_band(score, artifacts=None):
    """The band (dict from risk_bands.json) a score falls into."""

    artifacts = artifacts or load_artifacts()

    for band in artifacts.bands:  # ordered from highest to lowest
        if score >= band["min_score"]:
            return band

    return artifacts.bands[-1]


def score_student(student_data, artifacts=None):
    """Validate and score one student."""

    artifacts = artifacts or load_artifacts()
    row, warnings, imputed = validate_student(student_data, artifacts)

    probability = float(artifacts.model.predict_proba(_frame(row, artifacts))[0, 1])
    band = risk_band(probability, artifacts)

    return {
        "row": row,
        "probability": probability,
        "percentile": relative_percentile(probability, artifacts),
        "band": band,
        "warnings": warnings,
        "imputed": imputed,
    }


# ============================================================
# EXPLANATIONS
# ============================================================

def _importance(contribution):
    magnitude = abs(contribution)
    if magnitude >= 1.0:
        return "strong"
    if magnitude >= 0.3:
        return "moderate"
    return "weak"


def _format_value(value, meta):
    unit = meta["unit"]
    if unit == "%":
        return f"{value:g}%"
    if meta["name"] == "Family_Income":
        return f"{value:,.0f}"
    return f"{value:g} {unit}".strip()


def feature_contributions(row, artifacts=None):
    """
    Contribution of each original input to the log-odds, relative to the
    average training student.

    * Numeric: coefficient x standardised value. Zero means "exactly at the
      training average".
    * Categorical: coefficient of the student's category minus the
      frequency-weighted average coefficient of all categories, so one
      contribution per input (no encoded column names).

    The contributions add up exactly to (student's log-odds - log-odds of the
    "average" student).
    """

    artifacts = artifacts or load_artifacts()
    transformed = artifacts.model.named_steps["preprocessor"].transform(_frame(row, artifacts))
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    names = artifacts.model.named_steps["preprocessor"].get_feature_names_out()
    values = dict(zip(names, transformed[0]))

    contributions = []

    for name, meta in artifacts.numeric.items():
        key = f"numerical__{name}"
        coef = artifacts.coefficients[key]
        z = values[key]
        raw = row[name]
        is_imputed = _is_missing(raw)
        value = meta["imputation_value"] if is_imputed else raw

        contributions.append({
            "feature": name,
            "kind": "numeric",
            "contribution": float(coef * z),
            "value": value,
            "imputed": is_imputed,
            "coefficient": float(coef),
        })

    for name, meta in artifacts.categorical.items():
        coefs = {c: artifacts.coefficients[f"categorical__{name}_{c}"] for c in meta["categories"]}
        reference = sum(meta["training_frequency"][c] * coefs[c] for c in meta["categories"])
        raw = row[name]
        is_imputed = _is_missing(raw)
        category = meta["imputation_value"] if is_imputed else raw

        contributions.append({
            "feature": name,
            "kind": "categorical",
            "contribution": float(coefs[category] - reference),
            "value": category,
            "imputed": is_imputed,
        })

    return contributions


def describe_contribution(item, artifacts=None):
    """Turn one contribution into an advisor-facing factor with direction."""

    artifacts = artifacts or load_artifacts()
    increases = item["contribution"] > 0
    effect = "increases risk" if increases else "reduces risk"

    if item["kind"] == "numeric":
        meta = artifacts.numeric[item["feature"]]
        label = meta["label"]
        above = item["value"] > meta["training_mean"]
        position = "above" if above else "below"
        level = "higher" if above else "lower"
        risk = "higher" if increases else "lower"

        detail = (
            f"{label} ({_format_value(item['value'], meta)}) is {position} the training average "
            f"({_format_value(round(meta['training_mean'], 2), meta)}); {level} values are "
            f"associated with {risk} predicted risk."
        )
        direction = f"{position} average"
        factor = label

    else:
        meta = artifacts.categorical[item["feature"]]
        factor = meta["category_labels"][item["value"]]
        risk = "higher" if increases else "lower"
        detail = (
            f"{factor}: in the training data this group is associated with {risk} "
            "predicted risk than the average student."
        )
        direction = item["value"]

    return {
        "factor": factor,
        "feature": item["feature"],
        "effect": effect,
        "direction": direction,
        "importance": _importance(item["contribution"]),
        "contribution": round(item["contribution"], 4),
        "detail": detail,
    }


def explain_row(row, top_n=5, artifacts=None):
    """Risk-increasing and risk-reducing factors for a validated row."""

    artifacts = artifacts or load_artifacts()
    items = [
        c for c in feature_contributions(row, artifacts)
        if not c["imputed"] and abs(c["contribution"]) >= MIN_CONTRIBUTION
    ]

    increasing = sorted((c for c in items if c["contribution"] > 0), key=lambda c: -c["contribution"])
    reducing = sorted((c for c in items if c["contribution"] < 0), key=lambda c: c["contribution"])

    return (
        [describe_contribution(c, artifacts) for c in increasing[:top_n]],
        [describe_contribution(c, artifacts) for c in reducing[:top_n]],
    )
