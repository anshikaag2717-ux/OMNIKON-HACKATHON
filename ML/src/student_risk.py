from model_service import score_student
from predict import build_prediction
from Explain_model import build_explanation
from recommendation import generate_recommendations


def assess_student(student_data):
    """
    Complete student dropout-risk assessment.

    Combines:
    1. ML prediction (estimated probability, relative percentile, risk band)
    2. Model explanation (direction-aware factors)
    3. Intervention recommendations

    The student is validated and scored once; the prediction and the
    explanation are both built from that single result.

    Raises model_service.InvalidStudentData for data that cannot be scored.
    """

    # -----------------------------
    # 1. Validate and score (the only model call)
    # -----------------------------
    result = score_student(student_data)

    prediction = build_prediction(result)

    risk_level = prediction["risk_level"]

    # -----------------------------
    # 2. Explain prediction
    # -----------------------------
    explanation = build_explanation(result)

    risk_factors = explanation["risk_increasing_factors"]

    risk_reducing_factors = explanation["risk_reducing_factors"]

    # -----------------------------
    # 3. Generate recommendations
    # -----------------------------
    recommendations = generate_recommendations(
        risk_level,
        risk_factors
    )

    # -----------------------------
    # 4. Return complete result
    # The first six keys are unchanged from the original response; the rest
    # were added in M1 (ignored_inputs in M2).
    # -----------------------------
    return {
        "risk_probability": prediction["risk_probability"],
        "risk_percentage": prediction["risk_percentage"],
        "risk_level": risk_level,

        "risk_factors": risk_factors,

        "risk_reducing_factors": risk_reducing_factors,

        "recommendations": recommendations,

        "relative_risk_percentile": prediction["relative_risk_percentile"],
        "risk_band_label": prediction["risk_band_label"],
        "suggested_action": prediction["suggested_action"],
        "model_version": prediction["model_version"],
        "input_warnings": prediction["input_warnings"],
        "imputed_inputs": prediction["imputed_inputs"],
        "ignored_inputs": result["ignored"],
        "interpretation_note": prediction["interpretation_note"],
        "explanation_note": explanation["explanation_note"],
    }
