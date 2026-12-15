from predict import predict_dropout
from Explain_model import explain_prediction
from recommendation import generate_recommendations


def assess_student(student_data):
    """
    Complete student dropout-risk assessment.

    Combines:
    1. ML prediction (estimated probability, relative percentile, risk band)
    2. Model explanation (direction-aware factors)
    3. Intervention recommendations

    Raises model_service.InvalidStudentData for data that cannot be scored.
    """

    # -----------------------------
    # 1. Get prediction (validates the input)
    # -----------------------------
    prediction = predict_dropout(student_data)

    risk_level = prediction["risk_level"]

    # -----------------------------
    # 2. Explain prediction
    # -----------------------------
    explanation = explain_prediction(student_data)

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
    # were added in M1.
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
        "interpretation_note": prediction["interpretation_note"],
        "explanation_note": explanation["explanation_note"],
    }
