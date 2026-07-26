from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class PredictionResponse(BaseModel):
    filename: str
    predicted_label: str
    confidence: float
    all_scores: dict
    inference_time_ms: int
    prediction_id: Optional[str] = None
    model_version: str = "resnet18_v1.0"


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


class FeedbackRequest(BaseModel):
    prediction_id: str
    corrected_label: str
    notes: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: str
    message: str


class ModelInfo(BaseModel):
    version: str
    architecture: str
    num_classes: int
    class_names: List[str]
    val_accuracy: Optional[float] = None
    val_f1_score: Optional[float] = None
    created_at: Optional[datetime] = None


class ModelsListResponse(BaseModel):
    models: List[ModelInfo]


class TrainingMetric(BaseModel):
    epoch: int
    train_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    learning_rate: Optional[float] = None
    epoch_duration_sec: Optional[float] = None


class MetricsResponse(BaseModel):
    model_version: str
    metrics: List[TrainingMetric]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    device: str
