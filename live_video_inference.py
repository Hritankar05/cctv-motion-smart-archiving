# live_video_inference.py
# ============================================================
# Real-Time CCTV Motion Detection — Inference Pipeline
# ============================================================
#
# Hybrid MOG2 + EfficientNet-B0 system:
#   - MOG2: Detects foreground motion regions and provides bounding boxes
#   - EfficientNet-B0: Classifies motion intensity (low / medium / high)
#   - RegionTracker: IoU-based tracking with temporal EMA smoothing
#
# The temporal input construction (3-frame crop → diff → 9ch stack)
# matches the training pipeline in motion_trainer.py EXACTLY.
# ============================================================

import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
import torchvision.models as models
from collections import deque
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
VIDEO_SOURCE  = str(BASE_DIR / "testunsafe.mov")  # or 0 for webcam
MODEL_WEIGHTS = str(BASE_DIR / "output" / "motion_efficientnet.pth")

IMG_SIZE         = 224     # Must match training
MIN_CONTOUR_AREA = 3000   # Minimum MOG2 contour area to consider

# Temporal smoothing
SMOOTHING_ALPHA      = 0.6   # EMA weight for current prediction (higher = less smoothing)
CONFIDENCE_THRESHOLD = 0.4   # Minimum softmax confidence to display a label

# Visual style
COLORS = {
    0: (0, 200, 255),    # Low:    Yellow
    1: (0, 140, 255),    # Medium: Orange
    2: (0, 0, 255),      # High:   Red
}
LABELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}


# ============================================================
# MODEL ARCHITECTURE (Must match motion_trainer.py exactly)
# ============================================================

class MotionEfficientNet(nn.Module):
    """
    EfficientNet-B0 classifier for 9-channel temporal motion input.
    Architecture mirrors motion_trainer.py — do not modify independently.
    """

    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)  # No pretrained download for inference

        # Adapt first conv for 9 input channels
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            9, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )
        backbone.features[0][0] = new_conv

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.pool(self.features(x))
        return self.classifier(feat)


# ============================================================
# REGION TRACKER (IoU-based tracking + temporal EMA smoothing)
# ============================================================

class RegionTracker:
    """
    Tracks motion regions across frames using IoU matching and
    applies exponential moving average to smooth predictions.

    This prevents flickering labels when MOG2 contours shift slightly
    between frames or when the model oscillates between classes.
    """

    def __init__(self, alpha=0.6, max_age=15):
        self.tracks = {}       # track_id -> {box, probs, age}
        self.next_id = 0
        self.alpha = alpha     # EMA weight for current frame
        self.max_age = max_age # frames before an unmatched track is removed

    def _iou(self, box1, box2):
        """Compute IoU between two (x, y, w, h) boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)

        inter = max(0, xb - xa) * max(0, yb - ya)
        union = w1 * h1 + w2 * h2 - inter

        return inter / union if union > 0 else 0

    def update(self, detections):
        """
        Match new detections to existing tracks and smooth probabilities.

        Args:
            detections: list of (box, raw_probs) where:
                box = (x, y, w, h) in pixel coordinates
                raw_probs = numpy array of shape (num_classes,)

        Returns:
            list of (box, smoothed_probs, track_id)
        """
        # Age out stale tracks
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        results = []
        matched_tracks = set()

        for box, probs in detections:
            # Find best matching existing track (minimum IoU: 0.3)
            best_iou = 0.3
            best_tid = None

            for tid, track in self.tracks.items():
                if tid in matched_tracks:
                    continue
                iou = self._iou(box, track["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                # Update existing track with EMA smoothing
                track = self.tracks[best_tid]
                track["probs"] = (
                    self.alpha * probs + (1 - self.alpha) * track["probs"]
                )
                track["box"] = box
                track["age"] = 0
                matched_tracks.add(best_tid)
                results.append((box, track["probs"], best_tid))
            else:
                # Create new track
                self.tracks[self.next_id] = {
                    "box": box,
                    "probs": probs,
                    "age": 0,
                }
                results.append((box, probs, self.next_id))
                self.next_id += 1

        return results


# ============================================================
# INFERENCE PIPELINE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Preview motion-intensity predictions without archiving footage."
    )
    parser.add_argument("--source", default=VIDEO_SOURCE,
                        help="Video file, camera index, or RTSP URL")
    parser.add_argument("--weights", default=MODEL_WEIGHTS,
                        help="Path to the trained EfficientNet-B0 state dictionary")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    weights = Path(args.weights).expanduser()
    if not weights.is_file():
        parser.error(f"Weights not found: {weights}. Train the model or supply --weights.")

    # ── Device ──
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Device: {device}")

    # ── Load Model ──
    model = MotionEfficientNet().to(device)
    model.load_state_dict(
        torch.load(weights, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"[INFO] Model loaded: {weights.name}")

    # ── Video Setup ──
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        return

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video: {source} "
          f"({total_frames} frames @ {fps_video:.0f} fps)")

    # MOG2 Background Subtractor (matches training ground-truth generator)
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=120, varThreshold=20, detectShadows=True
    )

    # Frame buffer: 3 consecutive frames for temporal differencing
    # This matches the training temporal strategy (t-80ms, t-40ms, t)
    frame_buffer = deque(maxlen=3)

    # Region tracker for temporal smoothing
    tracker = RegionTracker(alpha=SMOOTHING_ALPHA)

    # FPS counter
    fps_buffer = deque(maxlen=30)
    frame_count = 0

    print("[INFO] Pipeline ready. Press 'q' to quit.\n")

    # ── Main Video Loop ──
    while True:
        t0 = cv2.getTickCount()

        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        # Convert to RGB and add to buffer (matching training preprocessing)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(rgb_frame)

        display = frame.copy()

        # Apply MOG2 to get foreground mask
        fg_mask = back_sub.apply(frame)

        # We need all 3 frames in the buffer before feeding the model
        if len(frame_buffer) == 3:

            # Clean the MOG2 mask: remove shadows (value 127), keep foreground (255)
            _, clean_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
            clean_mask = cv2.dilate(clean_mask, None, iterations=2)

            # Find contours (motion regions)
            contours, _ = cv2.findContours(
                clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            detections = []

            for cnt in contours:
                if cv2.contourArea(cnt) > MIN_CONTOUR_AREA:
                    x, y, w, h = cv2.boundingRect(cnt)

                    # Clamp coordinates to frame boundaries
                    h_img, w_img = frame.shape[:2]
                    x1 = max(0, min(x, w_img - 1))
                    y1 = max(0, min(y, h_img - 1))
                    x2 = max(x1 + 1, min(x + w, w_img))
                    y2 = max(y1 + 1, min(y + h, h_img))

                    # ── Build 9-channel input (MUST match training exactly) ──
                    # Crop bounding box region from all 3 buffered frames
                    crop1 = cv2.resize(
                        frame_buffer[0][y1:y2, x1:x2],
                        (IMG_SIZE, IMG_SIZE),
                        interpolation=cv2.INTER_AREA
                    )
                    crop2 = cv2.resize(
                        frame_buffer[1][y1:y2, x1:x2],
                        (IMG_SIZE, IMG_SIZE),
                        interpolation=cv2.INTER_AREA
                    )
                    crop3 = cv2.resize(
                        frame_buffer[2][y1:y2, x1:x2],
                        (IMG_SIZE, IMG_SIZE),
                        interpolation=cv2.INTER_AREA
                    )

                    # Temporal differences (same computation as training)
                    diff1 = cv2.absdiff(crop1, crop2)
                    diff2 = cv2.absdiff(crop2, crop3)

                    # Stack: [diff1 | diff2 | current] → (224, 224, 9)
                    stacked = np.concatenate([diff1, diff2, crop3], axis=-1)

                    # Convert to tensor: (1, 9, 224, 224)
                    tensor = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0
                    tensor = tensor.unsqueeze(0).to(device)

                    # ── Inference ──
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

                    detections.append(((x1, y1, x2 - x1, y2 - y1), probs))

            # ── Temporal smoothing via region tracking ──
            tracked = tracker.update(detections)

            # ── Draw results ──
            for (bx, by, bw, bh), smoothed_probs, track_id in tracked:
                prediction = int(np.argmax(smoothed_probs))
                confidence = smoothed_probs[prediction]

                # Skip low-confidence detections
                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                color = COLORS[prediction]
                label = LABELS[prediction]

                # Bounding box (thickness scales with confidence)
                thickness = 2 + int(confidence * 2)
                cv2.rectangle(
                    display,
                    (bx, by), (bx + bw, by + bh),
                    color, thickness
                )

                # Label with solid background for readability
                label_text = f"{label} {confidence:.0%}"
                (tw, th), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.rectangle(
                    display,
                    (bx, by - th - 10), (bx + tw + 6, by),
                    color, -1
                )
                cv2.putText(
                    display, label_text,
                    (bx + 3, by - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2
                )

        # ── HUD: FPS counter ──
        elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        fps_buffer.append(1.0 / max(elapsed, 1e-6))
        avg_fps = np.mean(fps_buffer)
        frame_count += 1

        cv2.rectangle(display, (0, 0), (300, 40), (0, 0, 0), -1)
        cv2.putText(
            display, f"FPS: {avg_fps:.1f}  |  Frame: {frame_count}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2
        )

        # ── Display ──
        cv2.imshow("Motion Detector — EfficientNet-B0", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
