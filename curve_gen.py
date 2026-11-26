import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).parent
PLOT_DIR = BASE_DIR / "output"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------
# COMPLETE METRICS FROM YOUR TERMINAL RUN (EPOCHS 1 - 10)
# -----------------------------------------------------------
epochs = list(range(1, 11))

# Parsed from "Loss: train/val"
train_loss = [0.1869, 0.1095, 0.0855, 0.0720, 0.0620, 0.0542, 0.0476, 0.0430, 0.0390, 0.0370]
val_loss   = [0.4353, 0.3865, 0.3514, 0.3221, 0.3278, 0.3131, 0.3068, 0.3067, 0.3039, 0.2987]

# Parsed from "Acc: train/val"
train_acc  = [0.775, 0.862, 0.893, 0.911, 0.924, 0.935, 0.945, 0.950, 0.955, 0.958]
val_acc    = [0.831, 0.856, 0.874, 0.876, 0.870, 0.879, 0.883, 0.882, 0.884, 0.883]

# Parsed from "F1: val"
val_f1     = [0.835, 0.854, 0.875, 0.877, 0.871, 0.879, 0.883, 0.882, 0.884, 0.883]


# -----------------------------------------------------------
# GENERATE DUAL-PANEL PLOT
# -----------------------------------------------------------
plt.figure(figsize=(12, 5))

# Panel 1: Loss Curves
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, 'b-o', label='Train Loss', linewidth=2)
plt.plot(epochs, val_loss, 'r-o', label='Val Loss', linewidth=2)
# Highlight best checkpoint (Epoch 9 based on F1)
plt.axvline(x=9, color='k', linestyle='--', alpha=0.5, label='Best Checkpoint (Ep 9)')
plt.title('Training & Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.xticks(epochs)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Panel 2: Accuracy & F1 Curves
plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc, 'g-o', label='Train Acc', linewidth=2)
plt.plot(epochs, val_acc, 'm-o', label='Val Acc', linewidth=2)
plt.plot(epochs, val_f1, 'c--s', label='Val F1 (Weighted)', linewidth=1.5)
plt.axvline(x=9, color='k', linestyle='--', alpha=0.5, label='Best Checkpoint (Ep 9)')
plt.title('Training & Validation Metrics')
plt.xlabel('Epochs')
plt.ylabel('Score')
plt.xticks(epochs)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

output_path = PLOT_DIR / "training_history.png"
plt.savefig(output_path, dpi=300)
plt.close()

print(f"✓ Training history plot successfully saved to '{output_path}'!")