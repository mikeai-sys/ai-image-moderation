import os
import hashlib
from typing import Optional
from supabase import create_client, Client

_client: Optional[Client] = None


def get_supabase() -> Optional[Client]:
    """Get Supabase client. Returns None if not configured."""
    global _client
    if _client is None:
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        if url and key:
            _client = create_client(url, key)
        else:
            return None
    return _client


def save_image_record(filename, original_path, width=None, height=None, file_size=None):
    """Save image metadata to Supabase."""
    sb = get_supabase()
    if sb is None:
        return None
    
    # Compute hash
    sha256 = hashlib.sha256()
    try:
        with open(original_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        sha256_hash = sha256.hexdigest()
    except:
        sha256_hash = None
    
    data = {
        "filename": filename,
        "original_path": original_path,
        "width": width,
        "height": height,
        "file_size": file_size,
        "sha256_hash": sha256_hash,
    }
    
    result = sb.table("moderation_images").insert(data).execute()
    if result.data:
        return result.data[0]["id"]
    return None


def save_prediction(image_id, prediction, model_version):
    """Save prediction result to Supabase."""
    sb = get_supabase()
    if sb is None:
        return None
    
    data = {
        "image_id": image_id,
        "model_version": model_version,
        "predicted_label": prediction["predicted_label"],
        "confidence": prediction["confidence"],
        "all_scores": prediction.get("all_scores"),
        "inference_time_ms": prediction.get("inference_time_ms"),
    }
    
    result = sb.table("moderation_predictions").insert(data).execute()
    if result.data:
        return result.data[0]["id"]
    return None


def save_feedback(prediction_id, corrected_label, notes=None):
    """Save user feedback on a prediction."""
    sb = get_supabase()
    if sb is None:
        return None
    
    data = {
        "prediction_id": prediction_id,
        "corrected_label": corrected_label,
        "notes": notes,
    }
    
    result = sb.table("moderation_feedback").insert(data).execute()
    if result.data:
        return result.data[0]["id"]
    return None


def get_model_versions():
    """Get all model versions."""
    sb = get_supabase()
    if sb is None:
        return []
    
    result = sb.table("moderation_model_versions").select("*").order("created_at", desc=True).execute()
    return result.data if result.data else []


def get_training_metrics(model_version):
    """Get training metrics for a model version."""
    sb = get_supabase()
    if sb is None:
        return []
    
    # Get the model version record first
    version_result = sb.table("moderation_model_versions").select("id").eq("version", model_version).execute()
    if not version_result.data:
        return []
    
    model_version_id = version_result.data[0]["id"]
    
    # Get training metrics
    result = sb.table("moderation_training_metrics").select(
        "epoch, train_loss, train_accuracy, val_loss, val_accuracy, learning_rate, epoch_duration_sec"
    ).eq("model_version_id", model_version_id).order("epoch").execute()
    
    return result.data if result.data else []


def get_recent_predictions(limit=50, offset=0):
    """Get recent predictions."""
    sb = get_supabase()
    if sb is None:
        return []
    
    result = sb.table("moderation_predictions").select(
        "*, moderation_images!inner(filename)"
    ).order("created_at", desc=True).range(offset, offset + limit - 1).execute()
    
    return result.data if result.data else []
