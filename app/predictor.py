"""Utilities for serving predictions from the trained delivery model."""

from typing import Any

import joblib
import pandas as pd

from app.config import MODEL_PATH


# Loaded once when this module is imported, so every request reuses the same model.
MODEL = joblib.load(MODEL_PATH)

LABELS = {
    0: "Terlambat",
    1: "Tepat Waktu",
}


def predict(
        data: dict[str, Any]
    ) -> dict[str, int | str | float]:
    """
    Melakukan prediksi keterlambatan paket.

    Parameters
    ----------
    data : dict

    Returns
    -------
    dict
        prediction
        label
        probability
    """
    features = pd.DataFrame([data])
    prediction = int(MODEL.predict(features)[0])

    class_index = list(MODEL.classes_).index(prediction)
    probability = float(MODEL.predict_proba(features)[0][class_index])

    return {
        "prediction": prediction,
        "label": LABELS[prediction],
        "probability": probability,
    }
