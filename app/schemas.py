from typing import Literal

from pydantic import BaseModel, Field

# Request Schema
class PredictionRequest(BaseModel):

    Warehouse_block: Literal[
        "A",
        "B",
        "C",
        "D",
        "F"
    ]

    Mode_of_Shipment: Literal[
        "Flight",
        "Road",
        "Ship"
    ]

    Customer_care_calls: int = Field(
        ge=0,
        le=10,
        example=4
    )

    Customer_rating: int = Field(
        ge=1,
        le=5,
        example=3
    )

    Cost_of_the_Product: int = Field(
        gt=0,
        example=250
    )

    Prior_purchases: int = Field(
        ge=0,
        example=3
    )

    Product_importance: Literal[
        "low",
        "medium",
        "high"
    ]

    Gender: Literal[
        "M",
        "F"
    ]

    Discount_offered: int = Field(
        ge=0,
        le=100,
        example=15
    )

    Weight_in_gms: int = Field(
        gt=0,
        example=3500
    )

# Response Schema
class PredictionResponse(BaseModel):

    prediction: int

    label: str

    probability: float

# Health Schema
class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    metadata_loaded: bool

    model_name: str

    api_version: str

# Root Schema
class RootResponse(BaseModel):

    title: str
    version: str
    description: str
    docs: str
    health: str
    prediction: str