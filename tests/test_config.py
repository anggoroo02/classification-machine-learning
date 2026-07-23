"""Tests for application configuration values and model artifacts."""

from pathlib import Path

import pytest

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    METADATA_PATH,
    MODEL_PATH,
    metadata_exists,
    model_exists,
)


def test_model_path_is_path() -> None:
    """The configured model location must use pathlib.Path."""
    assert isinstance(MODEL_PATH, Path)


def test_metadata_path_is_path() -> None:
    """The configured metadata location must use pathlib.Path."""
    assert isinstance(METADATA_PATH, Path)


@pytest.mark.parametrize("value", [API_TITLE, API_VERSION, API_DESCRIPTION])
def test_api_metadata_is_not_empty(value: str) -> None:
    """API metadata displayed to clients must be populated."""
    assert value


def test_model_path_exists() -> None:
    """The trained model artifact must be available."""
    assert MODEL_PATH.exists()


def test_metadata_path_exists() -> None:
    """The model metadata artifact must be available."""
    assert METADATA_PATH.exists()


def test_model_exists_returns_true() -> None:
    """The model availability helper must report the available artifact."""
    assert model_exists() is True


def test_metadata_exists_returns_true() -> None:
    """The metadata availability helper must report the available artifact."""
    assert metadata_exists() is True
