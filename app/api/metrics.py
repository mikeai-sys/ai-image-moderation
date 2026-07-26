from fastapi import APIRouter, HTTPException

from app.db.supabase import get_training_metrics
from app.db.models import MetricsResponse, TrainingMetric

router = APIRouter(tags=["metrics"])


@router.get("/metrics/{model_version}", response_model=MetricsResponse)
async def get_metrics(model_version: str):
    """Get training metrics for a specific model version."""
    metrics_data = get_training_metrics(model_version)
    
    metrics_list = []
    for m in metrics_data:
        metrics_list.append(TrainingMetric(
            epoch=m.get("epoch", 0),
            train_loss=m.get("train_loss"),
            train_accuracy=m.get("train_accuracy"),
            val_loss=m.get("val_loss"),
            val_accuracy=m.get("val_accuracy"),
            learning_rate=m.get("learning_rate"),
            epoch_duration_sec=m.get("epoch_duration_sec"),
        ))
    
    return MetricsResponse(model_version=model_version, metrics=metrics_list)
