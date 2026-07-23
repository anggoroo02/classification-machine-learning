"""Integration tests for the root endpoint."""

from fastapi.testclient import TestClient

from app.config import API_DESCRIPTION, API_TITLE, API_VERSION


def test_root_returns_ok(client: TestClient) -> None:
    """The root endpoint responds successfully."""
    assert client.get("/").status_code == 200


def test_root_returns_json(client: TestClient) -> None:
    """The root endpoint returns JSON content."""
    response = client.get("/")
    assert response.headers["content-type"].startswith("application/json")


def test_root_contains_expected_fields(client: TestClient) -> None:
    """The root response exposes all documented API links and metadata."""
    response_data = client.get("/").json()
    assert set(response_data) == {
        "title",
        "version",
        "description",
        "docs",
        "health",
        "prediction",
    }


def test_root_title_matches_config(client: TestClient) -> None:
    """The root title matches the configured API title."""
    assert client.get("/").json()["title"] == API_TITLE


def test_root_version_matches_config(client: TestClient) -> None:
    """The root version matches the configured API version."""
    assert client.get("/").json()["version"] == API_VERSION


def test_root_description_matches_config(client: TestClient) -> None:
    """The root description matches the configured API description."""
    assert client.get("/").json()["description"] == API_DESCRIPTION


def test_root_docs_link(client: TestClient) -> None:
    """The root response links to Swagger documentation."""
    assert client.get("/").json()["docs"] == "/docs"


def test_root_health_link(client: TestClient) -> None:
    """The root response links to the health endpoint."""
    assert client.get("/").json()["health"] == "/health"


def test_root_prediction_link(client: TestClient) -> None:
    """The root response links to the prediction endpoint."""
    assert client.get("/").json()["prediction"] == "/predict-keterlambatan"
