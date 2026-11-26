import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix

# Import your existing setup from motion_trainer.py
from motion_trainer import (
    MotionEfficientNet, MotionDataset, evaluate, get_device,
    TEST_CSV, TEST_VIDEO, CROP_CACHE_DIR, MODEL_OUT, PLOT_DIR,
    NUM_CLASSES, BATCH_SIZE, NUM_WORKERS, CLASS_NAMES
)
from torch.utils.data import DataLoader

def plot_confusion_matrix(y_true, y_pred, save_dir):
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Test Set Confusion Matrix (Normalized)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "confusion_matrix.png", dpi=300)
    plt.close()

def main():
    device = get_device()
    print("→ Loading test dataset...")
    test_ds = MotionDataset(TEST_CSV, CROP_CACHE_DIR, TEST_VIDEO, train=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print("→ Loading saved model weights...")
    model = MotionEfficientNet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(MODEL_OUT, map_location=device, weights_only=True))

    print("→ Running evaluation on test set...")
    test_metrics = evaluate(model, test_loader, device)

    print(f"\n  Classification Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"  Weighted F1 Score       : {test_metrics['f1_weighted']:.4f}")

    print("→ Saving confusion matrix plot...")
    plot_confusion_matrix(test_metrics["targets"], test_metrics["preds"], PLOT_DIR)
    print(f"✓ Success! Confusion matrix saved to '{PLOT_DIR}/confusion_matrix.png'")

if __name__ == "__main__":
    main()