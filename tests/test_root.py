"""Test module reserved for the root endpoint."""

from fastapi.testclient import TestClient


def test_client_fixture_is_available(client: TestClient) -> None:
    """Confirm that the shared FastAPI test client is configured."""
    assert isinstance(client, TestClient)
