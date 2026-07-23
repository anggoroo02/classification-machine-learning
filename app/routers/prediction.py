"""Prediction endpoint for delivery-delay classification."""

from fastapi import APIRouter

from app.predictor import predict
from app.schemas import PredictionRequest, PredictionResponse


router = APIRouter()


@router.post(
    "/predict-keterlambatan",
    response_model=PredictionResponse,
)
def predict_keterlambatan(request: PredictionRequest) -> PredictionResponse:
    """Predict whether a package will arrive on time or be delayed."""
    prediction_result = predict(request.model_dump())
    return PredictionResponse(**prediction_result)
