"""Integration tests for the health endpoint."""

import json

from fastapi.testclient import TestClient

from app.config import API_VERSION, METADATA_PATH


def test_health_returns_ok(client: TestClient) -> None:
    """The health endpoint responds successfully."""
    assert client.get("/health").status_code == 200


def test_health_returns_json(client: TestClient) -> None:
    """The health endpoint returns JSON content."""
    response = client.get("/health")
    assert response.headers["content-type"].startswith("application/json")


def test_health_contains_expected_fields(client: TestClient) -> None:
    """The health response includes all documented status fields."""
    response_data = client.get("/health").json()
    assert set(response_data) == {
        "status",
        "model_loaded",
        "metadata_loaded",
        "model_name",
        "api_version",
    }


def test_health_status_is_healthy(client: TestClient) -> None:
    """Available model artifacts result in a healthy status."""
    assert client.get("/health").json()["status"] == "healthy"


def test_health_reports_model_loaded(client: TestClient) -> None:
    """The health response reports the available model artifact."""
    assert client.get("/health").json()["model_loaded"] is True


def test_health_reports_metadata_loaded(client: TestClient) -> None:
    """The health response reports the available metadata artifact."""
    assert client.get("/health").json()["metadata_loaded"] is True


def test_health_model_name_matches_metadata(client: TestClient) -> None:
    """The reported model name matches the metadata artifact."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert client.get("/health").json()["model_name"] == metadata["model_name"]


def test_health_api_version_matches_config(client: TestClient) -> None:
    """The reported API version matches application configuration."""
    assert client.get("/health").json()["api_version"] == API_VERSION
