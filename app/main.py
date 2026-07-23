from fastapi import FastAPI

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
)
from app.routers.prediction import router as prediction_router

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

app.include_router(prediction_router)
