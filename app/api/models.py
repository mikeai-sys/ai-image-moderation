from fastapi import APIRouter, HTTPException

from app.db.supabase import get_model_versions
from app.db.models import ModelsListResponse, ModelInfo
from app.config import settings

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsListResponse)
async def list_models():
    """List all available model versions."""
    models_data = get_model_versions()
    
    model_list = []
    for m in models_data:
        model_list.append(ModelInfo(
            version=m.get("version", "unknown"),
            architecture=m.get("architecture", ""),
            num_classes=m.get("num_classes", 0),
            class_names=m.get("class_names", []),
            val_accuracy=m.get("val_accuracy"),
            val_f1_score=m.get("val_f1_score"),
            created_at=m.get("created_at"),
        ))
    
    return ModelsListResponse(models=model_list)
