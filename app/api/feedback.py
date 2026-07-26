from fastapi import APIRouter, HTTPException

from app.db.supabase import save_feedback
from app.db.models import FeedbackRequest, FeedbackResponse

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackRequest):
    """Submit correction feedback for a prediction."""
    feedback_id = save_feedback(
        prediction_id=feedback.prediction_id,
        corrected_label=feedback.corrected_label,
        notes=feedback.notes,
    )
    
    if feedback_id is None:
        raise HTTPException(
            status_code=500,
            detail="Failed to save feedback (Supabase not configured or error)"
        )
    
    return FeedbackResponse(id=feedback_id, message="Feedback recorded")
