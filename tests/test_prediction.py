"""Integration tests for the prediction endpoint."""

from typing import Any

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
