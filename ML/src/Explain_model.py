"""
Explanations for individual predictions.

Each factor says which input it is about, in which direction it moves the
predicted risk, and why (relative to the average training student). Encoded
column names are never shown, Gender is not a model input and therefore never
appears, and every factor is described as an association, not a cause.

The implementation lives in model_service.py; this module keeps the original
explain_prediction() interface used by student_risk.py.
"""

from model_service import EXPLANATION_NOTE, explain_row, score_student


def explain_prediction(student_data, top_n=5):
    """
    Returns
    -------
    dict
        risk_probability, risk_level,
        risk_increasing_factors, risk_reducing_factors
            lists of {factor, feature, effect, direction, importance,
            contribution, detail}
        explanation_note
    """

    return build_explanation(score_student(student_data), top_n=top_n)


def build_explanation(result, top_n=5):
    """Explanation fields from an already-scored student (model_service.score_student)."""

    increasing, reducing = explain_row(result["row"], top_n=top_n)

    return {
        "risk_probability": round(result["probability"], 4),
        "risk_level": result["band"]["name"],
        "risk_increasing_factors": increasing,
        "risk_reducing_factors": reducing,
        "explanation_note": EXPLANATION_NOTE,
    }
