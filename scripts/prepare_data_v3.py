#!/usr/bin/env python3
"""
Ultimate data preparation: download LFW face dataset for safe class,
so the model learns faces = normal/safe.
"""
import os
import sys
import random
import shutil
import urllib.request
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
NSFW_SOURCE = Path.home() / "Downloads" / "nsfw"
LFW_URL = "https://vis-www.cs.umass.edu/lfw/lfw.tgz"
LFW_DIR = DATA_DIR / "raw" / "lfw"


def download_lfw():
    """Download and extract LFW face dataset (13,000+ face images, all safe people)."""
    if LFW_DIR.exists() and len(os.listdir(LFW_DIR)) > 100:
        print(f"LFW already downloaded: {sum(len(files) for _, _, files in os.walk(LFW_DIR))} images")
        return

    tgz_path = DATA_DIR / "raw" / "lfw.tgz"
    if not tgz_path.exists():
        print("\nDownloading LFW dataset (200MB)...")
        def report(block, blocksize, total):
            if block % 100 == 0:
                pct = min(100, block * blocksize * 100 / total) if total > 0 else 0
                print(f"  {pct:.0f}%", end="\r")
        urllib.request.urlretrieve(LFW_URL, tgz_path, reporthook=report)
        print("\nDownload complete!")

    print("Extracting LFW...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=DATA_DIR / "raw")
    print(f"LFW extracted to {LFW_DIR}")


def collect_lfw_images(max_images=3000):
    """Collect LFW images (all safe faces)."""
    safe_dir = DATA_DIR / "raw" / "safe"
    safe_dir.mkdir(parents=True, exist_ok=True)

    # Collect all LFW images
    lfw_images = []
    for root, dirs, files in os.walk(LFW_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                lfw_images.append(os.path.join(root, f))

    random.shuffle(lfw_images)
    print(f"Found {len(lfw_images)} LFW face images")

    # Copy to safe dir
    copied = 0
    for i, src in enumerate(lfw_images):
        if copied >= max_images:
            break
        dst = safe_dir / f"lfw_{i:05d}.jpg"
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
        if (i + 1) % 500 == 0:
            print(f"  Copied {copied}/{min(len(lfw_images), max_images)}")

    print(f"Total safe images in raw/safe/: {copied}")


def add_diverse_safe_images(target_total=4000):
    """Add more diverse safe images to reach target total."""
    safe_dir = DATA_DIR / "raw" / "safe"
    existing = len([f for f in os.listdir(safe_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    needed = max(0, target_total - existing)
    
    if needed <= 0:
        print(f"Already have {existing} safe images, skipping additional download")
        return

    print(f"\nNeed {needed} more diverse safe images")
    urls = []
    for i in range(needed + 100):
        seed = f"div_{i}_{random.randint(0, 1000000)}"
        urls.append(f"https://picsum.photos/seed/{seed}/800/600")

    def download_one(url, save_path):
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0'
            })
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                if len(data) > 2048:
                    with open(save_path, 'wb') as f:
                        f.write(data)
                    return True
        except:
            pass
        return False

    import concurrent.futures
    downloaded = existing
    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as ex:
        futures = []
        for i, url in enumerate(urls):
            if downloaded >= target_total:
                break
            save_path = safe_dir / f"diverse_{i:04d}.jpg"
            if save_path.exists():
                downloaded += 1
                continue
            futures.append(ex.submit(download_one, url, save_path))
        
        for f in concurrent.futures.as_completed(futures):
            if f.result():
                downloaded += 1
            if downloaded % 200 == 0:
                print(f"  Total safe: {downloaded}")

    final = len([f for f in os.listdir(safe_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"Final safe count: {final}")


def copy_nsfw_images():
    """Copy NSFW images to raw/unsafe."""
    unsafe_dir = DATA_DIR / "raw" / "unsafe"
    unsafe_dir.mkdir(parents=True, exist_ok=True)

    nsfw_files = sorted([
        f for f in os.listdir(NSFW_SOURCE)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    copied = 0
    for f in nsfw_files:
        dst = unsafe_dir / f
        if not dst.exists():
            shutil.copy2(NSFW_SOURCE / f, dst)
            copied += 1

    print(f"NSFW images: {len(nsfw_files)} ({copied} new)")


def create_splits():
    """Create balanced train/val/test splits."""
    safe_images = sorted([
        f for f in os.listdir(DATA_DIR / "raw" / "safe")
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    unsafe_images = sorted([
        f for f in os.listdir(DATA_DIR / "raw" / "unsafe")
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    random.seed(42)
    random.shuffle(safe_images)
    random.shuffle(unsafe_images)

    # Use all unsafe, match safe count for balance
    n_unsafe = len(unsafe_images)
    n_safe = min(len(safe_images), n_unsafe * 2)  # allow up to 2x safe for variety
    
    print(f"\nUsing: {n_safe} safe, {n_unsafe} unsafe")
    print(f"  (more safe images helps model learn diverse 'normal' visuals)")

    safe_used = safe_images[:n_safe]
    unsafe_used = unsafe_images[:n_unsafe]

    def split(images, train_pct=0.7, val_pct=0.15):
        n = len(images)
        n_train = int(n * train_pct)
        n_val = int(n * val_pct)
        return {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:],
        }

    safe_splits = split(safe_used)
    unsafe_splits = split(unsafe_used)

    # Clean existing and copy new
    for split_name in ['train', 'val', 'test']:
        for cls in ['safe', 'unsafe']:
            cls_dir = DATA_DIR / split_name / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for f in os.listdir(cls_dir):
                (cls_dir / f).unlink()

    for split_name in ['train', 'val', 'test']:
        for img in safe_splits[split_name]:
            shutil.copy2(DATA_DIR / "raw" / "safe" / img, DATA_DIR / split_name / "safe" / img)
        for img in unsafe_splits[split_name]:
            shutil.copy2(DATA_DIR / "raw" / "unsafe" / img, DATA_DIR / split_name / "unsafe" / img)

        n1 = len(safe_splits[split_name])
        n2 = len(unsafe_splits[split_name])
        print(f"  {split_name}: {n1} safe + {n2} unsafe = {n1+n2}")

    # Verify
    total = sum(len(os.listdir(DATA_DIR / s / c)) for s in ['train','val','test'] for c in ['safe','unsafe'])
    print(f"\nTotal dataset: {total} images")


if __name__ == "__main__":
    download_lfw()
    collect_lfw_images(max_images=3000)
    add_diverse_safe_images(target_total=4000)
    copy_nsfw_images()
    create_splits()
    print("\nDone!")
