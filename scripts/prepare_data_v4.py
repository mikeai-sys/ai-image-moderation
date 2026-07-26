#!/usr/bin/env python3
"""
Download 5000+ diverse safe images from picsum.
Many will contain people -> model learns people != unsafe.
"""
import os, sys, random, shutil, time, concurrent.futures, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
DATA_DIR = Path(__file__).parent.parent / "data"
NSFW_SOURCE = Path.home() / "Downloads" / "nsfw"

TARGET_SAFE = 5000


def download(url, save_path):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
            if len(data) > 2048:
                with open(save_path, 'wb') as f: f.write(data)
                return True
    except:
        pass
    return False


def download_safe():
    safe_dir = DATA_DIR / "raw" / "safe"
    safe_dir.mkdir(parents=True, exist_ok=True)
    existing = len([f for f in os.listdir(safe_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"Existing: {existing}")
    needed = max(0, TARGET_SAFE - existing)
    if needed <= 0: return print(f"Already have {existing}")
    
    urls = [f"https://picsum.photos/seed/big_{i}_{random.randint(0,999999)}/800/600" for i in range(needed + 200)]
    downloaded = existing
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futures = []
        for i, url in enumerate(urls):
            if downloaded >= TARGET_SAFE: break
            sp = safe_dir / f"big_{i:05d}.jpg"
            if sp.exists(): downloaded += 1; continue
            futures.append(ex.submit(download, url, sp))
        for f in concurrent.futures.as_completed(futures):
            if f.result(): downloaded += 1
            if downloaded % 500 == 0: print(f"  {downloaded}/{TARGET_SAFE}")
    final = len([f for f in os.listdir(safe_dir) if f.endswith(('.jpg','.jpeg','.png'))])
    print(f"Final safe: {final}")


def copy_nsfw():
    d = DATA_DIR / "raw" / "unsafe"
    d.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(NSFW_SOURCE):
        if f.lower().endswith(('.jpg','.jpeg','.png')) and not (d / f).exists():
            shutil.copy2(NSFW_SOURCE / f, d / f)
    print(f"NSFW: {len(os.listdir(d))}")


def create_splits():
    safe = [f for f in os.listdir(DATA_DIR/"raw"/"safe") if f.endswith(('.jpg','.jpeg','.png'))]
    unsafe = [f for f in os.listdir(DATA_DIR/"raw"/"unsafe") if f.endswith(('.jpg','.jpeg','.png'))]
    random.seed(42)
    random.shuffle(safe)
    random.shuffle(unsafe)
    
    n_safe = len(safe)
    n_unsafe = len(unsafe)
    print(f"\nSafe: {n_safe}, Unsafe: {n_unsafe}")
    
    # Use all safe (diverse), all unsafe, class weights will handle imbalance
    def split(imgs, train_pct=0.7, val_pct=0.15):
        n = len(imgs)
        return {'train': imgs[:int(n*train_pct)], 'val': imgs[int(n*train_pct):int(n*(train_pct+val_pct))], 'test': imgs[int(n*(train_pct+val_pct)):]}
    
    safe_s = split(safe)
    unsafe_s = split(unsafe)
    
    for sp in ['train','val','test']:
        for c in ['safe','unsafe']:
            p = DATA_DIR / sp / c; p.mkdir(parents=True, exist_ok=True)
            for f in os.listdir(p): (p/f).unlink()
        for img in safe_s[sp]: shutil.copy2(DATA_DIR/"raw"/"safe"/img, DATA_DIR/sp/"safe"/img)
        for img in unsafe_s[sp]: shutil.copy2(DATA_DIR/"raw"/"unsafe"/img, DATA_DIR/sp/"unsafe"/img)
        print(f"  {sp}: {len(safe_s[sp])} safe + {len(unsafe_s[sp])} unsafe = {len(safe_s[sp])+len(unsafe_s[sp])}")
    
    total = sum(len(os.listdir(DATA_DIR/s/c)) for s in ['train','val','test'] for c in ['safe','unsafe'])
    print(f"\nTotal: {total} images")


if __name__ == "__main__":
    copy_nsfw()
    download_safe()
    create_splits()
