# motion_trainer.py
# ============================================================
# CCTV Motion Intensity Classifier — EfficientNet-B0
# ============================================================

import os
import cv2
import time
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_VIDEO = str(BASE_DIR / "unsafewalk.mov")
TRAIN_CSV   = str(BASE_DIR / "logs" / "unsafewalk_motion_log.csv")

TEST_VIDEO  = str(BASE_DIR / "testunsafe.mov")
TEST_CSV    = str(BASE_DIR / "logs" / "testunsafe_motion_log.csv")

CACHE_DIR      = str(BASE_DIR / "frame_cache")
CROP_CACHE_DIR = str(BASE_DIR / "crop_cache")  # NEW: Stores only 224x224 crops
MODEL_OUT      = str(BASE_DIR / "output" / "motion_efficientnet.pth")
PLOT_DIR       = str(BASE_DIR / "output")

IMG_SIZE      = 224       
BATCH_SIZE    = 64
EPOCHS        = 10
LR            = 1e-4
WARMUP_EPOCHS = 2
VAL_SPLIT     = 0.15      
NUM_WORKERS   = 4          
SEED          = 42
PATIENCE      = 5          

CLASS_MAP   = {"low": 0, "medium": 1, "high": 2}
CLASS_NAMES = ["low", "medium", "high"]
NUM_CLASSES = 3

FRAME_OFFSETS = (0.080, 0.040, 0.000)   
MSE_BOUNDARIES = {"low_medium": 50.0, "medium_high": 100.0}
BOUNDARY_MARGIN = 10.0   
JPEG_QUALITY = 50         


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# CACHING PIPELINES
# ============================================================

def _cache_path(cache_dir, video_name, ts):
    ts = max(0.0, float(ts))
    return Path(cache_dir) / f"{video_name}_{ts:.3f}.jpg"

def _is_cached(path):
    return path.exists() and path.stat().st_size > 0

def build_frame_cache(csv_path, video_path, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_name = Path(video_path).stem
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    needed_ts = set()
    for ts in df["timestamp_sec"]:
        val = float(ts)
        for offset in FRAME_OFFSETS:
            needed_ts.add(round(max(0.0, val - offset), 3))

    missing_ts = sorted([
        ts for ts in needed_ts if not _is_cached(_cache_path(cache_dir, video_name, ts))
    ])

    if not missing_ts:
        print(f"  ✓ Full-frame cache verified for '{video_name}'.")
        return

    print(f"  → Extracting {len(missing_ts)} full frames for '{video_name}'...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps): fps = 25.0

    frame_map = {}
    for ts in missing_ts:
        f_idx = int(round(ts * fps))
        if f_idx not in frame_map: frame_map[f_idx] = []
        frame_map[f_idx].append(ts)

    max_frame = max(frame_map.keys()) if frame_map else -1
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    curr_frame = 0

    pbar = tqdm(total=len(missing_ts), desc="    Caching", leave=False)
    while curr_frame <= max_frame:
        ret, frame = cap.read()
        if not ret: break
        if curr_frame in frame_map:
            for ts in frame_map[curr_frame]:
                fpath = _cache_path(cache_dir, video_name, ts)
                cv2.imwrite(str(fpath), frame, encode_params)
                pbar.update(1)
        curr_frame += 1
    pbar.close()
    cap.release()

def build_crop_cache(csv_path, frame_cache_dir, crop_cache_dir, video_path):
    """
    NEW: Reads the CSV, loads the full cached frames, crops them to 224x224, 
    and saves them. Bypasses on-the-fly resizing during training.
    """
    crop_cache_dir = Path(crop_cache_dir)
    crop_cache_dir.mkdir(parents=True, exist_ok=True)
    video_name = Path(video_path).stem
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["level"] = df["level"].astype(str).str.strip().str.lower()
    df = df[df["level"].isin(CLASS_MAP)].reset_index(drop=True)
    
    # Check if this CSV is already processed by checking the last row's crops
    last_idx = len(df) - 1
    last_path = crop_cache_dir / f"{video_name}_{last_idx}_t3.jpg"
    if last_path.exists():
        print(f"  ✓ Pre-cropped cache verified for '{video_name}'.")
        return

    print(f"  → Generating 224x224 crops for '{video_name}' (One-time process)...")
    
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 90] # Keep crops high quality
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="    Cropping", leave=False):
        ts = float(row["timestamp_sec"])
        bx, by, bw, bh = int(row["box_x"]), int(row["box_y"]), int(row["box_w"]), int(row["box_h"])
        
        timestamps = [
            round(max(0.0, ts - FRAME_OFFSETS[0]), 3),
            round(max(0.0, ts - FRAME_OFFSETS[1]), 3),
            round(max(0.0, ts), 3)
        ]
        
        for t_idx, t_val in enumerate(timestamps):
            out_path = crop_cache_dir / f"{video_name}_{idx}_t{t_idx+1}.jpg"
            if out_path.exists(): continue
                
            frame_path = _cache_path(frame_cache_dir, video_name, t_val)
            if not frame_path.exists():
                crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                else:
                    h_img, w_img = frame.shape[:2]
                    x1 = max(0, min(bx, w_img - 1))
                    y1 = max(0, min(by, h_img - 1))
                    x2 = max(x1 + 1, min(bx + bw, w_img))
                    y2 = max(y1 + 1, min(by + bh, h_img))
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                    else:
                        crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                        
            cv2.imwrite(str(out_path), crop, encode_params)


# ============================================================
# CCTV DATA AUGMENTATION
# ============================================================

def augment_crop_triplet(crop1, crop2, crop3):
    c1, c2, c3 = crop1.copy(), crop2.copy(), crop3.copy()
    if np.random.random() < 0.5:
        c1 = np.ascontiguousarray(np.flip(c1, axis=1))
        c2 = np.ascontiguousarray(np.flip(c2, axis=1))
        c3 = np.ascontiguousarray(np.flip(c3, axis=1))

    if np.random.random() < 0.5:
        alpha = np.random.uniform(0.8, 1.2)
        beta  = np.random.uniform(-20, 20)
        c1 = np.clip(alpha * c1.astype(np.float32) + beta, 0, 255).astype(np.uint8)
        c2 = np.clip(alpha * c2.astype(np.float32) + beta, 0, 255).astype(np.uint8)
        c3 = np.clip(alpha * c3.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    # Optimized Gaussian Noise (Vectorized)
    results = []
    for c in [c1, c2, c3]:
        if np.random.random() < 0.3:
            sigma = np.random.uniform(2, 8)
            noise = np.random.normal(0, sigma, c.shape).astype(np.float32)
            c = cv2.add(c.astype(np.float32), noise)
            c = np.clip(c, 0, 255).astype(np.uint8)
        results.append(c)

    return results[0], results[1], results[2]


# ============================================================
# DATASET
# ============================================================

class MotionDataset(Dataset):
    def __init__(self, csv_path, crop_cache_dir, video_path, train=True):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        df["level"] = df["level"].astype(str).str.strip().str.lower()
        df = df[df["level"].isin(CLASS_MAP)].reset_index(drop=True)

        self.df = df
        self.crop_dir = Path(crop_cache_dir)
        self.video_name = Path(video_path).stem
        self.train = train

        self.labels = df["level"].map(CLASS_MAP).values.astype(np.int64)
        self.mse_values = df["mse"].values.astype(np.float32)
        self.sample_weights = self._compute_boundary_weights()

    def _compute_boundary_weights(self):
        weights = np.ones(len(self.mse_values), dtype=np.float32)
        for boundary_mse in MSE_BOUNDARIES.values():
            distance = np.abs(self.mse_values - boundary_mse)
            mask = distance < BOUNDARY_MARGIN
            weights[mask] = np.clip(0.3 + 0.7 * (distance[mask] / BOUNDARY_MARGIN), 0.3, 1.0)
        return weights

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # NEW: Load ultra-fast pre-cropped JPEGs directly
        crops = []
        for t_idx in [1, 2, 3]:
            path = self.crop_dir / f"{self.video_name}_{idx}_t{t_idx}.jpg"
            img = cv2.imread(str(path))
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            crops.append(img)
            
        crop1, crop2, crop3 = crops

        if self.train:
            crop1, crop2, crop3 = augment_crop_triplet(crop1, crop2, crop3)

        diff1 = cv2.absdiff(crop1, crop2)
        diff2 = cv2.absdiff(crop2, crop3)

        stacked = np.concatenate([diff1, diff2, crop3], axis=-1)
        tensor = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0

        label  = torch.tensor(self.labels[idx], dtype=torch.long)
        weight = torch.tensor(self.sample_weights[idx], dtype=torch.float32)

        return tensor, label, weight


# ============================================================
# MODEL: EfficientNet-B0
# ============================================================
class MotionEfficientNet(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            9, old_conv.out_channels, kernel_size=old_conv.kernel_size,
            stride=old_conv.stride, padding=old_conv.padding, bias=False
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:] = mean_w.repeat(1, 6, 1, 1)

        backbone.features[0][0] = new_conv
        #for i, block in enumerate(backbone.features):
            #if i < 3:
               # for p in block.parameters(): p.requires_grad = False

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(1280, 256),
            nn.ReLU(), nn.Dropout(dropout / 2), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.pool(self.features(x))
        return self.classifier(feat)


# ============================================================
# SCHEDULER & LOSS
# ============================================================
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            min_scale = self.min_lr / self.base_lrs[0]
            scale = min_scale + (1 - min_scale) * 0.5 * (1 + math.cos(math.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * scale

def make_sampler(labels):
    counts = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, len(weights), replacement=True)

def compute_class_weights(labels, device):
    counts = Counter(labels)
    total = sum(counts.values())
    
    # Calculate raw inverse frequency
    raw = [total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)]
    
    # Apply cube-root scaling to soften the imbalance penalty
    alpha = torch.pow(torch.tensor(raw, dtype=torch.float32), 1.0 / 3.0)
    
    return alpha.to(device)

def train_epoch(model, loader, optimizer, class_weights, device):
    model.train()
    total_loss = correct = total = 0
    for x, y_cls, sample_weights in tqdm(loader, desc="  └─ Training ", leave=False):
        x, y_cls, sample_weights = x.to(device), y_cls.to(device), sample_weights.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        ce = F.cross_entropy(logits, y_cls, reduction='none', label_smoothing=0.05)
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** 2.0) * ce
        loss = (class_weights[y_cls] * focal * sample_weights).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_cls)
        correct += (logits.argmax(1) == y_cls).sum().item()
        total += len(y_cls)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    total_loss = total = 0
    for x, y_cls, _ in tqdm(loader, desc="  └─ Evaluating", leave=False):
        x, y_cls = x.to(device), y_cls.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y_cls)
        total_loss += loss.item() * len(y_cls)
        total += len(y_cls)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_targets.extend(y_cls.cpu().numpy())
    return {
        "loss": total_loss / total, "accuracy": accuracy_score(all_targets, all_preds),
        "f1_weighted": f1_score(all_targets, all_preds, average="weighted", zero_division=0),
        "preds": all_preds, "targets": all_targets,
    }

# ============================================================
# MAIN
# ============================================================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*64}\n  CCTV Motion Intensity Classifier — EfficientNet-B0\n{'='*64}")

    # 1. Full Frame Cache (Will instantly skip if already done)
    print("── 1. Verifying Full Frames ──")
    build_frame_cache(TRAIN_CSV, TRAIN_VIDEO, CACHE_DIR)
    build_frame_cache(TEST_CSV, TEST_VIDEO, CACHE_DIR)

    # 2. Pre-Crop Cache (New speed optimization)
    print("\n── 2. Building Pre-Cropped Cache ──")
    build_crop_cache(TRAIN_CSV, CACHE_DIR, CROP_CACHE_DIR, TRAIN_VIDEO)
    build_crop_cache(TEST_CSV, CACHE_DIR, CROP_CACHE_DIR, TEST_VIDEO)

    print("\n── Creating Datasets ──")
    full_ds_train = MotionDataset(TRAIN_CSV, CROP_CACHE_DIR, TRAIN_VIDEO, train=True)
    full_ds_eval  = MotionDataset(TRAIN_CSV, CROP_CACHE_DIR, TRAIN_VIDEO, train=False)
    test_ds       = MotionDataset(TEST_CSV,  CROP_CACHE_DIR, TEST_VIDEO,  train=False)

    n_val = int(len(full_ds_train) * VAL_SPLIT)
    train_indices = list(range(len(full_ds_train) - n_val))
    val_indices   = list(range(len(full_ds_train) - n_val, len(full_ds_train)))

    train_ds = Subset(full_ds_train, train_indices)
    val_ds   = Subset(full_ds_eval,  val_indices)
    train_labels = [full_ds_train.labels[i] for i in train_indices]

    # Removed pin_memory to fix MPS warning
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=make_sampler(train_labels), num_workers=NUM_WORKERS, persistent_workers=True, prefetch_factor=4)
    val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True, prefetch_factor=4)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True, prefetch_factor=4)

    model = MotionEfficientNet(num_classes=NUM_CLASSES).to(device)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_EPOCHS, EPOCHS)
    class_weights = compute_class_weights(train_labels, device)

    print(f"\n{'='*64}\n  TRAINING\n{'='*64}")
    best_val_f1 = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        t0 = time.time()
        scheduler.step(epoch)
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, class_weights, device)
        val_metrics = evaluate(model, val_loader, device)

        if val_metrics["f1_weighted"] > best_val_f1:
            best_val_f1 = val_metrics["f1_weighted"]
            torch.save(model.state_dict(), MODEL_OUT)
            tag = "  ✓ saved"
            patience_counter = 0
        else:
            tag = ""
            patience_counter += 1

        print(f"  Ep {epoch+1:2d}/{EPOCHS} │ Loss: {train_loss:.4f}/{val_metrics['loss']:.4f} │ Acc: {train_acc:.3f}/{val_metrics['accuracy']:.3f} │ F1: {val_metrics['f1_weighted']:.3f} │ {time.time()-t0:.1f}s{tag}")
        
        if patience_counter >= PATIENCE:
            print(f"\n  ⚠ Early stopping at epoch {epoch+1}")
            break
        if device.type == 'mps': torch.mps.empty_cache()

    print(f"\n{'='*64}\n  EVALUATING UNSEEN TEST VIDEO\n{'='*64}")
    model.load_state_dict(torch.load(MODEL_OUT, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, device)
    print(f"\n  Classification Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"  Weighted F1 Score        : {test_metrics['f1_weighted']:.4f}")

if __name__ == "__main__":
    main()
