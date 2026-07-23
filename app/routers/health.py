"""Health endpoint for the delivery prediction API."""

import json
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app import config
from app.schemas import HealthResponse


router = APIRouter()


def _read_metadata() -> dict[str, Any]:
    """Read and validate the model metadata without loading the model."""
    try:
        metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata is unavailable or invalid.",
        ) from error

    if not isinstance(metadata, dict) or not isinstance(
        metadata.get("model_name"), str
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata does not contain a valid model name.",
        )

    return metadata


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return the availability of the model artifacts and API metadata."""
    model_loaded = config.model_exists()
    metadata_loaded = config.metadata_exists()

    if not metadata_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata file is unavailable.",
        )

    metadata = _read_metadata()
    health_status = "healthy" if model_loaded and metadata_loaded else "unhealthy"

    return HealthResponse(
        status=health_status,
        model_loaded=model_loaded,
        metadata_loaded=metadata_loaded,
        model_name=metadata["model_name"],
        api_version=config.API_VERSION,
    )
