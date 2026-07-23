from fastapi import FastAPI

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
)
from app.routers.prediction import router as prediction_router
from app.routers.health import router as health_router
from app.routers.root import router as root_router

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

app.include_router(prediction_router)
app.include_router(health_router)
app.include_router(root_router)
