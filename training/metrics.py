import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix

def compute_metrics(y_true, y_pred, y_scores=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    return metrics

@torch.no_grad()
def evaluate_model(model, dataloader, device, class_names=None):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    running_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * inputs.size(0)
        
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    avg_loss = running_loss / len(dataloader.dataset)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = avg_loss
    
    if class_names:
        metrics["classification_report"] = classification_report(
            all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
        )
        metrics["confusion_matrix"] = confusion_matrix(all_labels, all_preds).tolist()
    
    return metrics, all_preds, all_labels, all_probs

def get_class_weights(dataset):
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    labels = [label for _, label in dataset.samples]
    classes = np.array(sorted(set(labels)))
    class_weights = compute_class_weight("balanced", classes=classes, y=np.array(labels))
    return torch.tensor(class_weights, dtype=torch.float)
