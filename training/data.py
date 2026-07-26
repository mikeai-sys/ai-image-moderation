import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms
from PIL import Image, ImageFile
import os
import random
import shutil
from collections import defaultdict

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True


def pil_loader(path):
    """Load an image with error handling for corrupted files."""
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        print(f"  Warning: Could not load {path}: {e}")
        # Return a blank image as fallback
        return Image.new('RGB', (224, 224), color='gray')

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_transform(train=True):
    return TRAIN_TRANSFORMS if train else VAL_TRANSFORMS

def load_data(train_dir, val_dir, test_dir, image_size=224, batch_size=32, num_workers=2):
    train_dataset = ImageFolder(root=train_dir, transform=get_transform(train=True), loader=pil_loader)
    val_dataset = ImageFolder(root=val_dir, transform=get_transform(train=False), loader=pil_loader)
    test_dataset = ImageFolder(root=test_dir, transform=get_transform(train=False), loader=pil_loader) if os.path.exists(test_dir) else None
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_dataset else None
    
    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx
    
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
    }

def split_data(input_dir, output_dir, val_pct=0.15, test_pct=0.15, seed=42):
    random.seed(seed)
    classes = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    
    for split_name in ["train", "val", "test"]:
        for cls in classes:
            os.makedirs(os.path.join(output_dir, split_name, cls), exist_ok=True)
    
    for cls in classes:
        cls_dir = os.path.join(input_dir, cls)
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
        random.shuffle(images)
        
        n_total = len(images)
        n_val = int(n_total * val_pct)
        n_test = int(n_total * test_pct)
        n_train = n_total - n_val - n_test
        
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        
        for split_name, split_images in splits.items():
            for img in split_images:
                src = os.path.join(input_dir, cls, img)
                dst = os.path.join(output_dir, split_name, cls, img)
                shutil.copy2(src, dst)
        
        print(f"{cls}: {n_train} train, {n_val} val, {n_test} test")
    
    print(f"\nSplit complete! Data saved to {output_dir}")
