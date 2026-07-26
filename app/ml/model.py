import os
import time
import torch
import torch.nn as nn
from PIL import Image
import torchvision.models as models

from app.ml.transforms import INFERENCE_TRANSFORM


class ModerationModel:
    """Singleton wrapper for the PyTorch content moderation model."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def initialize(self, model_path: str, num_classes: int = 2, class_names=None, device: str = "cpu"):
        if self._initialized:
            return
        
        self.device = torch.device(device if torch.device(device).type == "cpu" and device == "cpu" else device)
        if not torch.cuda.is_available() and device != "cpu":
            print(f"CUDA not available, falling back to CPU")
            self.device = torch.device("cpu")
        
        self.class_names = class_names or ["safe", "unsafe"]
        
        # Build model architecture
        weights = None
        self.model = models.resnet18(weights=weights)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, len(self.class_names)),
        )
        
        # Load weights
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            print("Model loaded successfully")
        else:
            print(f"WARNING: Model file not found at {model_path}")
            print("Model will use random weights (predictions will be unreliable)")
        
        self.model.to(self.device)
        self.model.eval()
        self._initialized = True
        print(f"Model initialized on {self.device}")
    
    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")
        
        start_time = time.time()
        
        # Preprocess
        tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(self.device)
        
        # Inference
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        
        # Get top prediction
        predicted_idx = probs.argmax().item()
        confidence = probs[predicted_idx].item()
        
        inference_time = int((time.time() - start_time) * 1000)
        
        return {
            "predicted_label": self.class_names[predicted_idx],
            "confidence": round(confidence, 4),
            "all_scores": {
                name: round(probs[i].item(), 4) 
                for i, name in enumerate(self.class_names)
            },
            "inference_time_ms": inference_time,
        }


# Module-level singleton accessor
_model_instance = None

def get_model() -> ModerationModel:
    global _model_instance
    if _model_instance is None:
        _model_instance = ModerationModel()
    return _model_instance
