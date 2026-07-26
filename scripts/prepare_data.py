#!/usr/bin/env python3
"""
Prepare the NSFW dataset for training.
Downloads safe images from Unsplash, copies NSFW images, and creates train/val/test splits.
"""
import os
import sys
import random
import shutil
import urllib.request
import concurrent.futures
import time
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
NSFW_SOURCE = Path.home() / "Downloads" / "nsfw"

# Unsplash image IDs for safe/clean images across diverse categories
# These are publicly available free images from Unsplash
UNSPLASH_SAFE_IDS = [
    # Nature / Landscapes
    "1506744038134-0444c8e8f6fc?w=800",  # mountains
    "1470071459604-25b1fc241a8d?w=800",  # forest
    "1507525429019-c5ecc2e1f7a9?w=800",  # beach
    "1469474925120-1e21c5c1f5b0?w=800",  # lake
    "1475922712961-0ab8f8a3e3c4?w=800",  # river
    "1518173946687-927d1e1e1098?w=800",  # sunset
    "1504198453319-5ce911bafcde?w=800",  # waterfall
    "1470071459604-25b1fc241a8d?w=800",  # trees
    "1441974231531-c375b3c00b17?w=800",  # leaves
    "1500382019948-1e1e6b1e8e1e?w=800",  # field
    "1504198453319-5ce911bafcde?w=800",  # ocean
    "1497435330707-1b5c3f2c6d4c?w=800",  # desert
    
    # Architecture / City
    "1513623954577-5d0b4b0b8b0b?w=800",  # building
    "1486328237224-3b0b0b0b0b0b?w=800",  # cityscape
    "1449824919140-6b0b0b0b0b0b?w=800",  # urban
    "1519603959322-1b0b0b0b0b0b?w=800",  # bridge
    "1506744038134-0444c8e8f6fc?w=800",  # street
    "1494526589912-0b0b0b0b0b0b?w=800",  # architecture
    
    # Food
    "1498833949929-5b0b0b0b0b0b?w=800",  # fruits
    "1504673162484-1b0b0b0b0b0b?w=800",  # coffee
    "1495478578-1b0b0b0b0b0b?w=800",  # meal
    "1504673162484-1b0b0b0b0b0b?w=800",  # dessert
    
    # Technology
    "1518770660439-4636190afb9d?w=800",  # circuit board
    "1498050108023-cf9e4f0b0b0b?w=800",  # laptop
    "1519389950473-4b0b0b0b0b0b?w=800",  # keyboard
    "1517694712202-14ddc8b0b0b0?w=800",  # robot
    
    # Animals
    "1504006992646-3b0b0b0b0b0b?w=800",  # dog
    "1517841905240-4b0b0b0b0b0b?w=800",  # cat
    "1504200426050-4b0b0b0b0b0b?w=800",  # bird
    "1518026022184-4b0b0b0b0b0b?w=800",  # horse
    
    # People / Lifestyle
    "1507003211169-0b0b0b0b0b0b?w=800",  # person
    "1506744038134-0444c8e8f6fc?w=800",  # walking
    "1507003211169-0b0b0b0b0b0b?w=800",  # reading
    
    # Abstract / Patterns
    "1518531318583-0b0b0b0b0b0b?w=800",  # pattern
    "1518531318583-0b0b0b0b0b0b?w=800",  # texture
]

# Additional safe image URLs from multiple categories
SAFE_URLS = [
    # Using picsum.photos - free placeholder images with diverse content
    f"https://picsum.photos/seed/{i}/800/600" for i in range(1, 501)
]

TARGET_SAFE_COUNT = 600  # match the NSFW dataset size


def download_image(url, save_path, timeout=15):
    """Download a single image from URL."""
    try:
        # Add headers to avoid blocking
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
            if len(data) > 1024:  # at least 1KB
                with open(save_path, 'wb') as f:
                    f.write(data)
                return True
    except Exception as e:
        pass
    return False


def prepare_dataset():
    """Main data preparation function."""
    print("=" * 60)
    print("  DATA PREPARATION FOR CONTENT MODERATION")
    print("=" * 60)
    
    # Step 1: Copy NSFW images
    print("\n[1/4] Copying NSFW images...")
    nsfw_images = sorted([
        f for f in os.listdir(NSFW_SOURCE)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    print(f"  Found {len(nsfw_images)} NSFW images")
    
    os.makedirs(DATA_DIR / "raw" / "unsafe", exist_ok=True)
    for img in nsfw_images:
        shutil.copy2(NSFW_SOURCE / img, DATA_DIR / "raw" / "unsafe" / img)
    print(f"  Copied {len(nsfw_images)} images to data/raw/unsafe/")
    
    # Step 2: Download safe images
    print("\n[2/4] Downloading safe images...")
    os.makedirs(DATA_DIR / "raw" / "safe", exist_ok=True)
    
    existing = os.listdir(DATA_DIR / "raw" / "safe")
    existing_count = len(existing)
    
    if existing_count >= TARGET_SAFE_COUNT:
        print(f"  Already have {existing_count} safe images, skipping download")
    else:
        needed = TARGET_SAFE_COUNT - existing_count
        print(f"  Need {needed} more safe images (have {existing_count})")
        
        # Try Unsplash URLs first
        downloaded = 0
        urls_to_try = []
        
        # Generate many safe image URLs from picsum (free, reliable)
        for i in range(needed + 50):  # download extra to account for failures
            seed = f"safe_{i}_{int(time.time())}"
            urls_to_try.append(f"https://picsum.photos/seed/{seed}/800/600")
        
        # Also add some Unsplash URLs
        for i, uid in enumerate(UNSPLASH_SAFE_IDS):
            if i < needed:
                urls_to_try.append(f"https://images.unsplash.com/photo-{uid}")
        
        # Download in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = []
            for i, url in enumerate(urls_to_try):
                if downloaded >= needed:
                    break
                save_path = DATA_DIR / "raw" / "safe" / f"safe_{i:04d}.jpg"
                if save_path.exists():
                    downloaded += 1
                    continue
                futures.append(executor.submit(download_image, url, save_path))
            
            for i, future in enumerate(concurrent.futures.as_completed(futures)):
                if future.result():
                    downloaded += 1
                if (i + 1) % 50 == 0:
                    print(f"    Progress: {downloaded}/{needed} downloaded")
        
        print(f"  Total safe images: {downloaded}")
    
    # Step 3: Create train/val/test split
    print("\n[3/4] Creating train/val/test splits...")
    
    # Count actual files
    safe_images = [f for f in os.listdir(DATA_DIR / "raw" / "safe") 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    unsafe_images = [f for f in os.listdir(DATA_DIR / "raw" / "unsafe") 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"  Safe images: {len(safe_images)}")
    print(f"  Unsafe images: {len(unsafe_images)}")
    
    # Balance the classes
    min_count = min(len(safe_images), len(unsafe_images))
    print(f"  Using {min_count} images per class (balanced)")
    
    random.shuffle(safe_images)
    random.shuffle(unsafe_images)
    
    safe_images = safe_images[:min_count]
    unsafe_images = unsafe_images[:min_count]
    
    # Split 70/15/15
    def split_data(images, train_pct=0.7, val_pct=0.15):
        n = len(images)
        n_train = int(n * train_pct)
        n_val = int(n * val_pct)
        return {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:],
        }
    
    safe_splits = split_data(safe_images)
    unsafe_splits = split_data(unsafe_images)
    
    for split_name in ['train', 'val', 'test']:
        for cls_name in ['safe', 'unsafe']:
            cls_dir = DATA_DIR / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            
            # Clear existing
            for f in os.listdir(cls_dir):
                (cls_dir / f).unlink()
    
    # Copy files to split directories
    for split_name in ['train', 'val', 'test']:
        for img in safe_splits[split_name]:
            shutil.copy2(DATA_DIR / "raw" / "safe" / img, DATA_DIR / split_name / "safe" / img)
        for img in unsafe_splits[split_name]:
            shutil.copy2(DATA_DIR / "raw" / "unsafe" / img, DATA_DIR / split_name / "unsafe" / img)
        
        n_safe = len(safe_splits[split_name])
        n_unsafe = len(unsafe_splits[split_name])
        print(f"  {split_name}: {n_safe} safe + {n_unsafe} unsafe = {n_safe + n_unsafe} images")
    
    # Step 4: Verify
    print("\n[4/4] Verification:")
    total = 0
    for split in ['train', 'val', 'test']:
        for cls in ['safe', 'unsafe']:
            count = len(os.listdir(DATA_DIR / split / cls))
            total += count
            print(f"  data/{split}/{cls}: {count} images")
    print(f"  Total: {total} images")
    
    print("\n" + "=" * 60)
    print("  DATA PREPARATION COMPLETE!")
    print("=" * 60)
    
    return {
        'safe': len(safe_images),
        'unsafe': len(unsafe_images),
        'total': total,
    }


if __name__ == "__main__":
    prepare_dataset()
