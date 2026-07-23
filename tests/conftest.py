"""Shared pytest fixtures for the FastAPI test suite."""

from collections.abc import Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide an isolated FastAPI test client for each test."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_prediction_payload() -> dict[str, Any]:
    """Provide a valid payload shared by predictor and API tests."""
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
