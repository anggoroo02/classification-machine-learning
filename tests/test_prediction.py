"""Integration tests for the prediction endpoint."""

from typing import Any

import pytest
from fastapi.testclient import TestClient


def test_prediction_returns_ok(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A valid prediction request responds successfully."""
    assert client.post("/predict-keterlambatan", json=valid_prediction_payload).status_code == 200


def test_prediction_returns_json(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A valid prediction response uses JSON content."""
    response = client.post("/predict-keterlambatan", json=valid_prediction_payload)
    assert response.headers["content-type"].startswith("application/json")


def test_prediction_contains_expected_fields(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A prediction response contains all documented fields."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert set(response_data) == {"prediction", "label", "probability"}


def test_prediction_is_binary(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """The API returns a supported binary prediction."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert response_data["prediction"] in {0, 1}


def test_prediction_label_is_supported(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """The API returns a supported delivery-status label."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert response_data["label"] in {"Terlambat", "Tepat Waktu"}


def test_prediction_probability_is_float(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """The API returns probability as a native Python float."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert isinstance(response_data["probability"], float)


def test_prediction_probability_is_in_unit_interval(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """The API returns probability within the valid interval."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert 0.0 <= response_data["probability"] <= 1.0


def test_identical_prediction_requests_are_deterministic(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """Repeated identical requests produce the same response."""
    first_response = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    second_response = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert first_response == second_response


def test_prediction_is_native_python_int(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """The serialized prediction value is a native Python integer."""
    response_data = client.post(
        "/predict-keterlambatan", json=valid_prediction_payload
    ).json()
    assert type(response_data["prediction"]) is int


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("Warehouse_block", "Z"),
        ("Mode_of_Shipment", "Train"),
        ("Product_importance", "urgent"),
        ("Gender", "X"),
    ],
)
def test_prediction_rejects_invalid_category(
    client: TestClient,
    valid_prediction_payload: dict[str, Any],
    field: str,
    invalid_value: str,
) -> None:
    """Invalid categorical values are rejected during request validation."""
    payload = {**valid_prediction_payload, field: invalid_value}
    response = client.post("/predict-keterlambatan", json=payload)
    assert response.status_code == 422


def test_prediction_rejects_missing_required_field(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A request without a required field is rejected."""
    payload = dict(valid_prediction_payload)
    del payload["Weight_in_gms"]

    response = client.post("/predict-keterlambatan", json=payload)

    assert response.status_code == 422


def test_prediction_rejects_wrong_data_type(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A request with a non-integer numeric field is rejected."""
    payload = {**valid_prediction_payload, "Customer_care_calls": "four"}
    response = client.post("/predict-keterlambatan", json=payload)
    assert response.status_code == 422


def test_prediction_rejects_null_value(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """A request with a null required value is rejected."""
    payload = {**valid_prediction_payload, "Customer_rating": None}
    response = client.post("/predict-keterlambatan", json=payload)
    assert response.status_code == 422


def test_prediction_rejects_empty_payload(client: TestClient) -> None:
    """An empty request payload is rejected."""
    response = client.post("/predict-keterlambatan", json={})
    assert response.status_code == 422


def test_prediction_ignores_extra_fields(
    client: TestClient, valid_prediction_payload: dict[str, Any]
) -> None:
    """An undeclared field is ignored by the default Pydantic configuration."""
    payload = {**valid_prediction_payload, "unexpected_field": "ignored"}
    response = client.post("/predict-keterlambatan", json=payload)
    assert response.status_code == 200
