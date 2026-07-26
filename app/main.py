import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import yaml

from app.api.router import api_router
from app.ml.model import get_model
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize model on startup."""
    # Load config for model info
    config_path = os.environ.get("CONFIG_PATH", "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = yaml.safe_load(f)
        class_names = config["model"]["class_names"]
        num_classes = config["model"]["num_classes"]
    else:
        class_names = ["safe", "unsafe"]
        num_classes = 2
    
    # Initialize model
    model = get_model()
    model.initialize(
        model_path=settings.model_path,
        num_classes=num_classes,
        class_names=class_names,
        device=settings.device,
    )
    
    yield
    
    # Cleanup
    pass


app = FastAPI(
    title="Image Content Moderation API",
    description="PyTorch-based image content moderation system. Upload images to classify them as safe or unsafe.",
    version="1.0.0",
    lifespan=lifespan,
)

# Include API router
app.include_router(api_router)

# Serve static files (frontend)
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    """Serve the main HTML page."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Welcome to Image Content Moderation API. Visit /docs for API documentation."}


@app.get("/health", tags=["system"])
async def health_check():
    """Health check endpoint."""
    model = get_model()
    return {
        "status": "ok",
        "model_loaded": model._initialized if hasattr(model, '_initialized') else False,
        "model_version": settings.model_version,
        "device": settings.device,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
