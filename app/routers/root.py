"""Root endpoint that describes the delivery prediction API."""

from fastapi import APIRouter

from app.config import API_DESCRIPTION, API_TITLE, API_VERSION
from app.schemas import RootResponse


router = APIRouter()


@router.get("/", response_model=RootResponse)
def get_root() -> RootResponse:
    """Return API metadata and links to its available endpoints."""
    return RootResponse(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        docs="/docs",
        health="/health",
        prediction="/predict-keterlambatan",
    )
