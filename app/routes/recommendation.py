from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from app.recommendation.service import RecommendationService

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])
service = RecommendationService()

class RecommendationRequest(BaseModel):
    skin_probabilities: dict[str, float] = Field(
        examples=[{"dry": 0.15, "normal": 0.10, "oily": 0.75}]
    )
    sensitivity: float = Field(ge=0, le=100, examples=[70])
    allergies: list[str] = []
    avoided_ingredients: list[str] = []
    categories: list[str] = []
    top_n: int = Field(default=10, ge=1, le=100)
    min_coverage: float = Field(default=0.30, ge=0, le=1)

@router.post("/products")
def products_recommendation(payload: RecommendationRequest):
    try:
        return service.recommend_products(**payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@router.post("/treatments")
def treatments_recommendation(payload: RecommendationRequest):
    try:
        return service.recommend_treatments(
            skin_probabilities=payload.skin_probabilities,
            sensitivity=payload.sensitivity,
            top_n=payload.top_n,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@router.post("/all")
def all_recommendations(payload: RecommendationRequest):
    try:
        data = payload.model_dump()
        product_result = service.recommend_products(**data)
        treatment_result = service.recommend_treatments(
            skin_probabilities=payload.skin_probabilities,
            sensitivity=payload.sensitivity,
            top_n=payload.top_n,
        )
        return {"products": product_result, "treatments": treatment_result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
