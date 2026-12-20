from model_service import PROBABILITY_NOTE, score_student


def predict_dropout(student_data):
    """
    Predict dropout risk for one student.

    Parameters
    ----------
    student_data : dict
        Student information using the dataset's column names. Fields the
        model does not use (such as Gender) are ignored.

    Returns
    -------
    dict
        risk_probability        estimated dropout probability (0-1)
        risk_percentage         the same, as a percentage
        relative_risk_percentile share of reference students with a lower score
        risk_level              "High", "Medium" or "Low" (capacity-based band)
        risk_band_label         advisor-facing band name
        suggested_action        what the band suggests
        model_version, input_warnings, imputed_inputs, interpretation_note

    Raises
    ------
    model_service.InvalidStudentData
        If a required value is missing, has the wrong type, is out of range,
        or is a category the model does not know.
    """

    return build_prediction(score_student(student_data))


def build_prediction(result):
    """Prediction fields from an already-scored student (model_service.score_student)."""

    band = result["band"]
    probability = result["probability"]

    return {
        "risk_probability": round(probability, 4),
        "risk_percentage": round(probability * 100, 2),
        "relative_risk_percentile": result["percentile"],
        "risk_level": band["name"],
        "risk_band_label": band["label"],
        "suggested_action": band["suggested_action"],
        "model_version": result["model_version"],
        "input_warnings": result["warnings"],
        "imputed_inputs": result["imputed"],
        "interpretation_note": PROBABILITY_NOTE,
    }
