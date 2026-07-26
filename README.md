# AI Image Moderation

A PyTorch-based image content moderation system that classifies images as **safe** or **unsafe** (NSFW). Features a ResNet18 model trained on thousands of diverse images with an interactive web app for testing.

## Features

- **Content Moderation**: Classifies images as safe or unsafe with confidence scores
- **No GPU Required**: Runs entirely on CPU — inference in ~50ms, training on thousands of images
- **Web Interface**: Upload images via drag-and-drop for instant predictions
- **Training Pipeline**: Train on your own dataset with data augmentation and label smoothing
- **API**: RESTful API for programmatic access
- **Supabase Integration**: Store predictions, training metrics, and user feedback
- **Dashboard**: View model performance metrics and training curves

## Architecture

```
├── app/                  # FastAPI web application
│   ├── main.py           # Server entry point
│   ├── api/              # REST API endpoints
│   ├── db/               # Supabase client wrapper
│   ├── ml/               # Model inference (ResNet18)
│   └── static/           # Frontend HTML (upload, dashboard, history)
├── training/             # PyTorch training pipeline
│   ├── train.py          # Training loop with early stopping
│   ├── model_builder.py  # ResNet18 with custom classification head
│   ├── data.py           # Data loading with augmentations
│   └── metrics.py        # Evaluation metrics
├── data/                 # Dataset organized by class
│   ├── train/safe/       # Safe training images
│   ├── train/unsafe/     # Unsafe training images
│   ├── val/safe/         # Validation images
│   └── test/safe/        # Test images
├── models/               # Saved model checkpoints
├── scripts/              # Setup and preparation scripts
└── config.yaml           # Model and training configuration
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Organize images into class folders:

```
data/
├── train/
│   ├── safe/       ← Put safe/normal images here
│   └── unsafe/     ← Put NSFW/inappropriate images here
├── val/
│   ├── safe/
│   └── unsafe/
└── test/
    ├── safe/
    └── unsafe/
```

> **Tip**: For best results, include plenty of images with people/faces in the safe class. The model needs diverse safe examples to avoid learning "person = unsafe" bias.

### 3. Train the Model

```bash
python3 -m training.train
```

Training uses a pretrained ResNet18 with:
- Random augmentation (rotation, color jitter, grayscale, blur)
- Label smoothing for better generalization
- Class weighting for imbalanced datasets
- Early stopping and learning rate scheduling

Model checkpoints are saved to `models/`.

### 4. Start the Web App

```bash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

### 5. Use the API

```bash
# Predict a single image
curl -s -X POST http://localhost:8000/api/v1/predict \
  -F "file=@/path/to/image.jpg" | python3 -m json.tool
```

Example response:
```json
{
  "predictions": [
    {
      "filename": "image.jpg",
      "predicted_label": "safe",
      "confidence": 0.9985,
      "all_scores": { "safe": 0.9985, "unsafe": 0.0015 },
      "inference_time_ms": 45,
      "model_version": "resnet18_20260724"
    }
  ]
}
```

## Web Interface

| Page | URL | Description |
|------|-----|-------------|
| **Upload** | `/` | Drag-and-drop image upload with results |
| **Dashboard** | `/static/dashboard.html` | Model performance metrics & training charts |
| **History** | `/static/history.html` | Past predictions with feedback |
| **API Docs** | `/docs` | Interactive Swagger documentation |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/predict` | Upload image for moderation |
| `GET` | `/api/v1/models` | List trained model versions |
| `GET` | `/api/v1/metrics/{version}` | Training metrics per epoch |
| `GET` | `/api/v1/predictions` | Prediction history (paginated) |
| `POST` | `/api/v1/feedback` | Submit prediction correction |
| `GET` | `/health` | Health check |

## Training on Your Own Dataset

### Configuration

Edit `config.yaml` to adjust training parameters:

```yaml
model:
  architecture: resnet18   # or resnet50 for larger model
  num_classes: 2           # safe, unsafe
  class_names: ["safe", "unsafe"]

training:
  batch_size: 32
  epochs: 20
  lr: 0.0003
  label_smoothing: 0.1     # helps generalization
```

### Adding More Classes

To add granular categories (e.g., `suggestive`, `violent`):
1. Create class folders in `data/train/`, `data/val/`, `data/test/`
2. Update `class_names` and `num_classes` in `config.yaml`
3. Retrain

## Supabase Integration (Optional)

Set your Supabase credentials in `.env`:

```
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_service_role_key
```

This enables:
- Storing prediction history
- Tracking model versions and training metrics
- Collecting user feedback for improvement

## Data Preparation Utilities

```bash
# Split a single folder into train/val/test
python3 -c "from training.data import split_data; split_data('data/raw', 'data')"

# Download diverse safe images for training
python3 scripts/prepare_data_v4.py
```

## Project Details

- **Framework**: PyTorch 2.x + torchvision
- **Backend**: FastAPI
- **Frontend**: Vanilla JavaScript + Tailwind CSS
- **Database**: Supabase (PostgreSQL)
- **Model**: ResNet18 (pretrained on ImageNet)
- **Augmentation**: RandomCrop, Rotation, ColorJitter, Grayscale, Blur
