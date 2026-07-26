import os
import sys
import time
import json
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.data import load_data, split_data
from training.model_builder import build_model, count_parameters
from training.metrics import evaluate_model, get_class_weights


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    # Load config
    config_path = os.environ.get("CONFIG_PATH", "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model_config = config["model"]
    train_config = config["training"]
    data_config = config["data"]
    
    # Create model version string
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_version = f"{model_config['architecture']}_{timestamp}"
    
    # TensorBoard
    writer = SummaryWriter(log_dir=f"runs/{model_version}")
    
    # Load data
    print("Loading data...")
    data = load_data(
        train_dir=data_config["train_dir"],
        val_dir=data_config["val_dir"],
        test_dir=data_config["test_dir"],
        image_size=data_config["image_size"],
        batch_size=train_config["batch_size"],
        num_workers=data_config["num_workers"],
    )
    
    class_names = data["class_names"]
    num_classes = len(class_names)
    print(f"Classes: {class_names}")
    print(f"Train samples: {len(data['train_dataset'])}")
    print(f"Val samples: {len(data['val_dataset'])}")
    
    # Build model
    print(f"Building {model_config['architecture']} (pretrained={model_config['pretrained']})...")
    model = build_model(
        num_classes=num_classes,
        pretrained=model_config["pretrained"],
        architecture=model_config["architecture"],
    )
    model = model.to(device)
    trainable, total = count_parameters(model)
    print(f"Parameters: {trainable:,} trainable / {total:,} total")
    
    # Loss with class weights
    class_weights = get_class_weights(data["train_dataset"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    
    # Training loop
    num_epochs = train_config["epochs"]
    patience = train_config["early_stopping_patience"]
    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    best_model_path = f"models/{model_version}.pt"
    
    print(f"\nStarting training for {num_epochs} epochs...")
    print("=" * 60)
    
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(model, data["train_loader"], criterion, optimizer, device)
        
        # Validate
        val_metrics, _, _, _ = evaluate_model(model, data["val_loader"], device, class_names)
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]
        
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]
        
        # Log to TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LR", current_lr, epoch)
        
        print(f"Epoch {epoch:2d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {epoch_time:.1f}s")
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Early stopping & checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> New best model saved (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break
    
    print("=" * 60)
    print(f"Training complete! Best val_acc: {best_val_acc:.4f}")
    
    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(best_model_path, weights_only=True, map_location=device))
    
    if data["test_loader"]:
        print("\nEvaluating on test set...")
        test_metrics, _, _, _ = evaluate_model(model, data["test_loader"], device, class_names)
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test F1 (weighted): {test_metrics['f1_weighted']:.4f}")
        
        if "classification_report" in test_metrics:
            print("\nClassification Report:")
            for cls_name, cls_metrics in test_metrics["classification_report"].items():
                if isinstance(cls_metrics, dict):
                    print(f"  {cls_name}: precision={cls_metrics['precision']:.3f}, recall={cls_metrics['recall']:.3f}, f1={cls_metrics['f1-score']:.3f}")
    
    writer.close()
    print(f"\nModel saved to: {best_model_path}")
    print(f"TensorBoard logs: runs/{model_version}")
    
    # --- Upload to Supabase (if configured) ---
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        
        if supabase_url and supabase_key:
            print("\nUploading model metadata to Supabase...")
            from supabase import create_client
            
            if "classification_report" in test_metrics:
                report = test_metrics["classification_report"]
                # Get class-wise f1 for macro avg
                macro_f1 = report.get("macro avg", {}).get("f1-score", test_metrics.get("f1_macro", 0))
            else:
                macro_f1 = test_metrics.get("f1_macro", 0)
            
            sb = create_client(supabase_url, supabase_key)
            
            # Insert model version
            model_version_data = {
                "version": model_version,
                "architecture": model_config["architecture"],
                "num_classes": num_classes,
                "class_names": class_names,
                "dataset_info": {
                    "n_train": len(data["train_dataset"]),
                    "n_val": len(data["val_dataset"]),
                    "n_test": len(data["test_dataset"]) if data["test_dataset"] else 0,
                },
                "hyperparams": {
                    "lr": train_config["lr"],
                    "batch_size": train_config["batch_size"],
                    "epochs": epoch,  # actual epochs run
                    "optimizer": train_config["optimizer"],
                    "weight_decay": train_config["weight_decay"],
                },
                "val_accuracy": best_val_acc,
                "val_f1_score": macro_f1,
                "model_path": best_model_path,
            }
            
            result = sb.table("moderation_model_versions").insert(model_version_data).execute()
            model_version_id = result.data[0]["id"]
            print(f"Model version recorded: {model_version} (id={model_version_id})")
            
            print("Upload complete!")
        else:
            print("\nSupabase not configured — skipping upload.")
            print("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env to enable.")
    except Exception as e:
        print(f"\nSupabase upload skipped/error: {e}")
    
    return best_model_path, model_version


if __name__ == "__main__":
    main()
