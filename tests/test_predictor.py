"""Unit tests for the predictor module."""

from copy import deepcopy
from typing import Any

import pytest

from app.predictor import predict


@pytest.fixture
def valid_payload() -> dict[str, Any]:
    """Provide a valid model input payload."""
    return {
        "Warehouse_block": "A",
        "Mode_of_Shipment": "Flight",
        "Customer_care_calls": 4,
        "Customer_rating": 3,
        "Cost_of_the_Product": 250,
        "Prior_purchases": 3,
        "Product_importance": "medium",
        "Gender": "M",
        "Discount_offered": 15,
        "Weight_in_gms": 3500,
    }


def test_predict_returns_dictionary(valid_payload: dict[str, Any]) -> None:
    """Prediction results are returned as a dictionary."""
    assert isinstance(predict(valid_payload), dict)


def test_predict_returns_expected_keys(valid_payload: dict[str, Any]) -> None:
    """Prediction results contain the public response fields."""
    assert set(predict(valid_payload)) == {"prediction", "label", "probability"}


def test_prediction_is_binary(valid_payload: dict[str, Any]) -> None:
    """The predicted class is one of the two supported classes."""
    assert predict(valid_payload)["prediction"] in {0, 1}


def test_label_is_supported(valid_payload: dict[str, Any]) -> None:
    """The prediction label matches a supported delivery status."""
    assert predict(valid_payload)["label"] in {"Terlambat", "Tepat Waktu"}


def test_probability_is_float(valid_payload: dict[str, Any]) -> None:
    """The prediction probability is converted to a native float."""
    assert isinstance(predict(valid_payload)["probability"], float)


def test_probability_is_in_unit_interval(valid_payload: dict[str, Any]) -> None:
    """The prediction probability is a valid probability value."""
    probability = predict(valid_payload)["probability"]
    assert 0.0 <= probability <= 1.0


def test_predict_is_deterministic(valid_payload: dict[str, Any]) -> None:
    """Identical input produces an identical prediction result."""
    assert predict(valid_payload) == predict(valid_payload)


def test_predict_does_not_mutate_input(valid_payload: dict[str, Any]) -> None:
    """Prediction leaves the caller's input dictionary unchanged."""
    original_payload = deepcopy(valid_payload)

    predict(valid_payload)

    assert valid_payload == original_payload
