from fastapi import APIRouter

from app.api.predict import router as predict_router
from app.api.models import router as models_router
from app.api.metrics import router as metrics_router
from app.api.feedback import router as feedback_router
from app.api.predictions import router as predictions_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(predict_router)
api_router.include_router(models_router)
api_router.include_router(metrics_router)
api_router.include_router(feedback_router)
api_router.include_router(predictions_router)
