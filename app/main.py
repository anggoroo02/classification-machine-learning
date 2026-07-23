from fastapi import FastAPI

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
)

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)