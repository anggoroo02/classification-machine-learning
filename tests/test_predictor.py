"""Unit tests for the predictor module."""

from copy import deepcopy
from typing import Any

from app.predictor import predict


def test_predict_returns_dictionary(valid_prediction_payload: dict[str, Any]) -> None:
    """Prediction results are returned as a dictionary."""
    assert isinstance(predict(valid_prediction_payload), dict)


def test_predict_returns_expected_keys(valid_prediction_payload: dict[str, Any]) -> None:
    """Prediction results contain the public response fields."""
    assert set(predict(valid_prediction_payload)) == {"prediction", "label", "probability"}


def test_prediction_is_binary(valid_prediction_payload: dict[str, Any]) -> None:
    """The predicted class is one of the two supported classes."""
    assert predict(valid_prediction_payload)["prediction"] in {0, 1}


def test_label_is_supported(valid_prediction_payload: dict[str, Any]) -> None:
    """The prediction label matches a supported delivery status."""
    assert predict(valid_prediction_payload)["label"] in {"Terlambat", "Tepat Waktu"}


def test_probability_is_float(valid_prediction_payload: dict[str, Any]) -> None:
    """The prediction probability is converted to a native float."""
    assert isinstance(predict(valid_prediction_payload)["probability"], float)


def test_probability_is_in_unit_interval(valid_prediction_payload: dict[str, Any]) -> None:
    """The prediction probability is a valid probability value."""
    probability = predict(valid_prediction_payload)["probability"]
    assert 0.0 <= probability <= 1.0


def test_predict_is_deterministic(valid_prediction_payload: dict[str, Any]) -> None:
    """Identical input produces an identical prediction result."""
    assert predict(valid_prediction_payload) == predict(valid_prediction_payload)


def test_predict_does_not_mutate_input(valid_prediction_payload: dict[str, Any]) -> None:
    """Prediction leaves the caller's input dictionary unchanged."""
    original_payload = deepcopy(valid_prediction_payload)

    predict(valid_prediction_payload)

    assert valid_prediction_payload == original_payload
