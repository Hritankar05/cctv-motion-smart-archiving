# live_video_inference.py
# ============================================================
# Real-Time CCTV Motion Detection — Inference Pipeline
# ============================================================
#
# Hybrid MOG2 + EfficientNet-B0 system:
#   - MOG2: Detects foreground motion regions and provides bounding boxes
#   - EfficientNet-B0: Classifies motion intensity (low / medium / high)
#   - RegionTracker: IoU-based tracking with temporal EMA smoothing
#   - SmartStorageManager: Dynamically archives footage based on events
# ============================================================

import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
import torchvision.models as models
from collections import deque
from pathlib import Path

# Import the live storage manager
from smart_storage import SmartStorageManager


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
VIDEO_SOURCE  = 0  # Webcam index, video file, or RTSP stream URL
MODEL_WEIGHTS = str(BASE_DIR / "output" / "motion_efficientnet.pth")

IMG_SIZE         = 224     # Must match training
MIN_CONTOUR_AREA = 3000   # Minimum MOG2 contour area to consider

# Temporal smoothing
SMOOTHING_ALPHA      = 0.6   # EMA weight for current prediction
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
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None) 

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
    def __init__(self, alpha=0.6, max_age=15):
        self.tracks = {}       
        self.next_id = 0
        self.alpha = alpha     
        self.max_age = max_age 

    def _iou(self, box1, box2):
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
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        results = []
        matched_tracks = set()

        for box, probs in detections:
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
                track = self.tracks[best_tid]
                track["probs"] = (
                    self.alpha * probs + (1 - self.alpha) * track["probs"]
                )
                track["box"] = box
                track["age"] = 0
                matched_tracks.add(best_tid)
                results.append((box, track["probs"], best_tid))
            else:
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
        description="Classify motion intensity and archive events with FFmpeg."
    )
    parser.add_argument("--source", default=str(VIDEO_SOURCE),
                        help="Camera index (default: 0), video file, or RTSP URL")
    parser.add_argument("--weights", default=MODEL_WEIGHTS,
                        help="Path to the trained EfficientNet-B0 state dictionary")
    parser.add_argument("--output", default="live_archive",
                        help="Directory for event clips, static snapshots, and timeline.json")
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
    print(f"[INFO] Live Camera Target FPS: {fps_video:.0f} fps")

    # MOG2 Background Subtractor
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=120, varThreshold=20, detectShadows=True
    )

    # Frame buffer for 3 frames
    frame_buffer = deque(maxlen=3)

    # Region tracker for temporal smoothing
    tracker = RegionTracker(alpha=SMOOTHING_ALPHA)
    
    # Initialize Live Storage (10-second max chunks for background processing)
    storage = SmartStorageManager(output_dir=args.output, fps=fps_video, max_chunk_seconds=10)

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

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(rgb_frame)

        display = frame.copy()
        fg_mask = back_sub.apply(frame)

        if len(frame_buffer) == 3:

            _, clean_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
            clean_mask = cv2.dilate(clean_mask, None, iterations=2)

            contours, _ = cv2.findContours(
                clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            detections = []

            for cnt in contours:
                if cv2.contourArea(cnt) > MIN_CONTOUR_AREA:
                    x, y, w, h = cv2.boundingRect(cnt)

                    h_img, w_img = frame.shape[:2]
                    x1 = max(0, min(x, w_img - 1))
                    y1 = max(0, min(y, h_img - 1))
                    x2 = max(x1 + 1, min(x + w, w_img))
                    y2 = max(y1 + 1, min(y + h, h_img))

                    # ── Build 9-channel input ──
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

                    diff1 = cv2.absdiff(crop1, crop2)
                    diff2 = cv2.absdiff(crop2, crop3)

                    stacked = np.concatenate([diff1, diff2, crop3], axis=-1)
                    tensor = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0
                    tensor = tensor.unsqueeze(0).to(device)

                    # ── Inference ──
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

                    detections.append(((x1, y1, x2 - x1, y2 - y1), probs))

            # ── Temporal smoothing via region tracking ──
            tracked = tracker.update(detections)

            # ── Update Smart Storage with current frame and tracking results ──
            storage.update(frame, tracked)

            # ── Draw results ──
            for (bx, by, bw, bh), smoothed_probs, track_id in tracked:
                prediction = int(np.argmax(smoothed_probs))
                confidence = smoothed_probs[prediction]

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                color = COLORS[prediction]
                label = LABELS[prediction]

                thickness = 2 + int(confidence * 2)
                cv2.rectangle(
                    display,
                    (bx, by), (bx + bw, by + bh),
                    color, thickness
                )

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
        cv2.imshow("Live CCTV Motion Detector — EfficientNet-B0", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── Final Cleanup ──
    cap.release()
    cv2.destroyAllWindows()
    storage.close()
    print(f"[INFO] Processed {frame_count} frames. Storage finalized.")


if __name__ == "__main__":
    main()
