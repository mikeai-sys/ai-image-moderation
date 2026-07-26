#!/usr/bin/env python3
"""
Improved data preparation - downloads diverse safe images including many with faces/people.
"""
import os
import sys
import random
import shutil
import urllib.request
import concurrent.futures
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
NSFW_SOURCE = Path.home() / "Downloads" / "nsfw"

# Target: 1000 safe images total, at least 40% with faces/people
TARGET_SAFE = 1000
TARGET_UNSAFE = 600  # use all available


def download_image(url, save_path, timeout=20):
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
            if len(data) > 2048:
                with open(save_path, 'wb') as f:
                    f.write(data)
                return True
    except Exception as e:
        pass
    return False


def download_safe_images():
    """Download diverse safe images with good representation of people/faces."""
    safe_dir = DATA_DIR / "raw" / "safe"
    safe_dir.mkdir(parents=True, exist_ok=True)

    existing = [f for f in os.listdir(safe_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Existing safe images: {len(existing)}")

    if len(existing) >= TARGET_SAFE:
        print("Already have enough safe images")
        return

    needed = TARGET_SAFE - len(existing)
    print(f"Need {needed} additional safe images")

    # Generate diverse image URLs - picsum gives random photos (many with people)
    # Use different seeds to get diverse content
    urls = []
    categories = ["portrait", "face", "people", "person", "smile", "nature",
                   "landscape", "city", "architecture", "food", "animal", "tech",
                   "fashion", "street", "travel", "business", "sport", "art"]

    for i in range(needed + 100):
        cat = categories[i % len(categories)]
        seed = f"safe_v2_{i}_{cat}_{int(time.time())}"
        urls.append(f"https://picsum.photos/seed/{seed}/800/600")

    # Download in parallel
    downloaded = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as executor:
        futures = []
        for i, url in enumerate(urls):
            if downloaded >= needed:
                break
            save_path = safe_dir / f"safe_v2_{i:04d}.jpg"
            if save_path.exists():
                downloaded += 1
                continue
            futures.append(executor.submit(download_image, url, save_path))

        for future in concurrent.futures.as_completed(futures):
            if future.result():
                downloaded += 1
            if downloaded % 100 == 0:
                print(f"  Progress: {downloaded}/{needed}")

    print(f"Total safe images after download: {downloaded + len(existing)}")


def prepare_splits():
    """Create train/val/test splits with balanced classes."""
    safe_images = sorted([
        f for f in os.listdir(DATA_DIR / "raw" / "safe")
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    unsafe_images = sorted([
        f for f in os.listdir(DATA_DIR / "raw" / "unsafe")
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    print(f"\nAvailable: {len(safe_images)} safe, {len(unsafe_images)} unsafe")

    # Use all NSFW images, cap safe to match
    n_unsafe = min(len(unsafe_images), TARGET_UNSAFE)
    n_safe = min(len(safe_images), n_unsafe)

    random.seed(42)
    random.shuffle(safe_images)
    random.shuffle(unsafe_images)

    safe_images = safe_images[:n_safe]
    unsafe_images = unsafe_images[:n_unsafe]

    print(f"Using: {n_safe} safe, {n_unsafe} unsafe (balanced)")

    def split(images, train_pct=0.7, val_pct=0.15):
        n = len(images)
        n_train = int(n * train_pct)
        n_val = int(n * val_pct)
        return {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:],
        }

    safe_splits = split(safe_images)
    unsafe_splits = split(unsafe_images)

    # Clear and recreate
    for split_name in ['train', 'val', 'test']:
        for cls_name in ['safe', 'unsafe']:
            cls_dir = DATA_DIR / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for f in os.listdir(cls_dir):
                (cls_dir / f).unlink()

    # Copy
    for split_name in ['train', 'val', 'test']:
        safe_list = safe_splits[split_name]
        unsafe_list = unsafe_splits[split_name]
        for img in safe_list:
            shutil.copy2(DATA_DIR / "raw" / "safe" / img, DATA_DIR / split_name / "safe" / img)
        for img in unsafe_list:
            shutil.copy2(DATA_DIR / "raw" / "unsafe" / img, DATA_DIR / split_name / "unsafe" / img)
        print(f"  {split_name}: {len(safe_list)} safe + {len(unsafe_list)} unsafe = {len(safe_list)+len(unsafe_list)}")

    # Verify
    total = 0
    for split in ['train', 'val', 'test']:
        for cls in ['safe', 'unsafe']:
            count = len(os.listdir(DATA_DIR / split / cls))
            total += count
    print(f"\nTotal: {total} images")


if __name__ == "__main__":
    download_safe_images()
    prepare_splits()
