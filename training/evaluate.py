import os
import sys
import yaml
import torch
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.data import load_data
from training.model_builder import build_model
from training.metrics import evaluate_model


def main():
    config_path = os.environ.get("CONFIG_PATH", "config.yaml")
    model_path = os.environ.get("MODEL_PATH", "models/resnet18_v1.0.pt")
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    data = load_data(
        train_dir=config["data"]["train_dir"],
        val_dir=config["data"]["val_dir"],
        test_dir=config["data"]["test_dir"],
        image_size=config["data"]["image_size"],
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"]["num_workers"],
    )
    
    # Build and load model
    model = build_model(
        num_classes=len(data["class_names"]),
        pretrained=False,
        architecture=config["model"]["architecture"],
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    print(f"Loaded model from {model_path}")
    
    # Evaluate
    loader = data.get("test_loader") or data["val_loader"]
    metrics, preds, labels, probs = evaluate_model(model, loader, device, data["class_names"])
    
    print(f"\nEvaluation Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  Precision: {metrics['precision_weighted']:.4f}")
    print(f"  Recall:    {metrics['recall_weighted']:.4f}")
    
    if "classification_report" in metrics:
        print("\nPer-class metrics:")
        for cls_name, cls_metrics in metrics["classification_report"].items():
            if isinstance(cls_metrics, dict):
                print(f"  {cls_name}: p={cls_metrics['precision']:.3f} r={cls_metrics['recall']:.3f} f1={cls_metrics['f1-score']:.3f}")


if __name__ == "__main__":
    main()
