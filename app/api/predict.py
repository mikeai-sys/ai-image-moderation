import os
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
import io

from app.ml.model import get_model
from app.db.supabase import save_image_record, save_prediction
from app.db.models import PredictionResponse, BatchPredictionResponse
from app.config import settings

router = APIRouter(tags=["predict"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}


@router.post("/predict", response_model=BatchPredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Upload an image for content moderation prediction."""
    
    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type {ext} not allowed. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Read file
    contents = await file.read()
    
    # Check file size
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File size exceeds {settings.max_file_size_mb}MB limit"
        )
    
    # Open image
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
    
    # Save to disk for record
    os.makedirs(settings.upload_dir, exist_ok=True)
    file_id = str(uuid.uuid4())
    save_path = os.path.join(settings.upload_dir, f"{file_id}{ext}")
    with open(save_path, "wb") as f:
        f.write(contents)
    
    # Get model and predict
    model = get_model()
    try:
        result = model.predict(image)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")
    
    # Save to Supabase (best effort)
    image_id = save_image_record(
        filename=file.filename,
        original_path=save_path,
        width=image.width,
        height=image.height,
        file_size=len(contents),
    )
    prediction_id = save_prediction(image_id, result, settings.model_version)
    
    return BatchPredictionResponse(predictions=[
        PredictionResponse(
            filename=file.filename,
            predicted_label=result["predicted_label"],
            confidence=result["confidence"],
            all_scores=result["all_scores"],
            inference_time_ms=result["inference_time_ms"],
            prediction_id=prediction_id if prediction_id else None,
            model_version=settings.model_version,
        )
    ])
