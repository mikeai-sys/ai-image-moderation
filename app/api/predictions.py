from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from pydantic import BaseModel

from app.db.supabase import get_recent_predictions

router = APIRouter(tags=["predictions"])


class PredictionHistoryItem(BaseModel):
    id: Optional[str] = None
    filename: str = "Unknown"
    predicted_label: str = "unknown"
    confidence: float = 0.0
    all_scores: Optional[dict] = None
    inference_time_ms: Optional[int] = None
    model_version: str = ""
    created_at: Optional[str] = None
    moderation_images: Optional[dict] = None


class PredictionsListResponse(BaseModel):
    predictions: list


@router.get("/predictions", response_model=PredictionsListResponse)
async def list_predictions(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    """Get recent predictions with pagination."""
    predictions_data = get_recent_predictions(limit=limit, offset=offset)
    
    predictions = []
    for p in predictions_data:
        # Extract filename from joined moderation_images data
        filename = "Unknown"
        if isinstance(p.get("moderation_images"), dict):
            filename = p["moderation_images"].get("filename", "Unknown")
        
        predictions.append({
            "id": p.get("id"),
            "filename": filename,
            "moderation_images": p.get("moderation_images"),
            "predicted_label": p.get("predicted_label", "unknown"),
            "confidence": p.get("confidence", 0),
            "all_scores": p.get("all_scores", {}),
            "inference_time_ms": p.get("inference_time_ms"),
            "model_version": p.get("model_version", ""),
            "created_at": p.get("created_at"),
        })
    
    return PredictionsListResponse(predictions=predictions)
