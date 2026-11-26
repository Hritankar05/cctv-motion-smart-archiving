"""
motion_classify.py  —  Deep Learning Ground-Truth Generator
=======================================================================
Detects motion regions, ignores ambient floor shadows via MOG2,
merges boxes via IoU, and calculates decoupled MSE strictly per-object.
"""

import cv2
import numpy as np
import argparse
import time
import csv
import random
from pathlib import Path
from collections import deque

BLUR_KERNEL    = 11
MSE_LOW        = 8
MSE_MEDIUM     = 25
MSE_HIGH       = 60

HISTORY_LEN    = 60
LOG_DIR        = "logs"

MIN_CONTOUR_AREA = 300     
IOU_MERGE_THRESH = 0.2     
DIST_MERGE_PX    = 40      

LEVELS = {
    "none":   {"label": "No Motion",     "color": (120, 120, 120)},
    "low":    {"label": "Low Motion",    "color": (0,   200, 255)},
    "medium": {"label": "Medium Motion", "color": (0,   165, 255)},
    "high":   {"label": "HIGH MOTION",   "color": (0,   0,   255)},
}

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

def classify_motion(mse):
    if mse < MSE_LOW: return "none"
    elif mse < MSE_MEDIUM: return "low"
    elif mse < MSE_HIGH: return "medium"
    else: return "high"

def seconds_to_timecode(seconds):
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

# ══════════════════════════════════════════════════════════════════
#  IoU + BOX MERGING MATH
# ══════════════════════════════════════════════════════════════════
def boxes_to_xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h

def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = boxes_to_xyxy(box_a)
    bx1, by1, bx2, by2 = boxes_to_xyxy(box_b)

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union = ((ax2 - ax1) * (ay2 - ay1)) + ((bx2 - bx1) * (by2 - by1)) - inter_area
    return inter_area / union if union > 0 else 0.0

def boxes_close(box_a, box_b, dist_px):
    ax1, ay1, ax2, ay2 = boxes_to_xyxy(box_a)
    bx1, by1, bx2, by2 = boxes_to_xyxy(box_b)
    ax1 -= dist_px; ay1 -= dist_px; ax2 += dist_px; ay2 += dist_px
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)

def merge_two_boxes(box_a, box_b):
    ax1, ay1, ax2, ay2 = boxes_to_xyxy(box_a)
    bx1, by1, bx2, by2 = boxes_to_xyxy(box_b)
    nx1, ny1 = min(ax1, bx1), min(ay1, by1)
    nx2, ny2 = max(ax2, bx2), max(ay2, by2)
    return (nx1, ny1, nx2 - nx1, ny2 - ny1)

def merge_overlapping_boxes(boxes, iou_thresh=IOU_MERGE_THRESH, dist_px=DIST_MERGE_PX):
    if not boxes: return []
    boxes = list(boxes)
    merge_ct = [1] * len(boxes)
    changed = True

    while changed:
        changed = False
        n = len(boxes)
        for i in range(n):
            if boxes[i] is None: continue
            for j in range(i + 1, n):
                if boxes[j] is None: continue
                if compute_iou(boxes[i], boxes[j]) > iou_thresh or boxes_close(boxes[i], boxes[j], dist_px):
                    boxes[i] = merge_two_boxes(boxes[i], boxes[j])
                    merge_ct[i] += merge_ct[j]
                    boxes[j] = None
                    merge_ct[j] = 0
                    changed = True

    return list(zip([b for b in boxes if b is not None], [c for c in merge_ct if c != 0]))

def get_motion_boxes(mask, min_area=MIN_CONTOUR_AREA):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(cnt) for cnt in contours if cv2.contourArea(cnt) > min_area]

def draw_mse_bar(frame, mse, level):
    h, w = frame.shape[:2]
    bar_x, bar_h, bar_top = w - 35, 200, 20
    max_mse = MSE_HIGH * 1.5

    filled = int(min(mse / max_mse, 1.0) * bar_h)
    color = LEVELS[level]["color"]

    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 20, bar_top + bar_h), (40, 40, 40), -1)
    cv2.rectangle(frame, (bar_x, bar_top + bar_h - filled), (bar_x + 20, bar_top + bar_h), color, -1)

    for thresh, lbl in [(MSE_LOW, "L"), (MSE_MEDIUM, "M"), (MSE_HIGH, "H")]:
        y = bar_top + bar_h - int(min(thresh / max_mse, 1.0) * bar_h)
        cv2.line(frame, (bar_x - 5, y), (bar_x + 25, y), (255, 255, 255), 1)
        cv2.putText(frame, lbl, (bar_x - 14, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.putText(frame, "MSE", (bar_x - 1, bar_top + bar_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════════════════
def run(source, calibrate):
    is_webcam = isinstance(source, int) or str(source).isdigit()
    source = int(source) if is_webcam else source
    video_name = "webcam" if is_webcam else Path(source).stem

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # High-IQ Background Subtractor (Deletes floor shadows)
    back_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=20, detectShadows=True)

    ret, prev_frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read first frame.")
        return

    prev_gray = preprocess(prev_frame)
    mse_history = deque(maxlen=HISTORY_LEN)
    fps_history = deque(maxlen=30)

    Path(LOG_DIR).mkdir(exist_ok=True)
    log_path = Path(LOG_DIR) / f"{video_name}_motion_log.csv"
    
    with open(log_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        
        # [FIX 1] Added frame_idx to CSV header
        writer.writerow([
            "video_name", "frame_idx", "timestamp_sec", "timecode", "level", "mse",
            "box_x", "box_y", "box_w", "box_h", "num_boxes_merged"
        ])
        
        logged_count = 0
        frame_idx = 0

        print(f"[INFO] Source resolution logged as: {video_w}x{video_h}")
        print(f"[INFO] Writing Deep-Learning safe CSV to: {log_path}")
        print("[INFO] Running... Press 'q' to quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret: break

            t0 = time.time()
            curr_gray = preprocess(frame)
            
            # 1. Grayscale diff (Used strictly for pixel math magnitude, NOT for finding contours)
            gray_diff = cv2.absdiff(prev_gray, curr_gray)

            # 2. MOG2 Mask (Used strictly for locating the solid physical objects)
            fg_mask = back_sub.apply(frame)
            
            # MOG2 marks physical matter as 255, and shadows as 127. Delete the 127s!
            _, clean_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
            clean_mask = cv2.dilate(clean_mask, None, iterations=2)

            raw_boxes = get_motion_boxes(clean_mask)
            merged_boxes = merge_overlapping_boxes(raw_boxes)

            # Get true VFR atomic container timestamp
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp_sec = (msec / 1000.0) if msec > 0 else (frame_idx / fps_video)
            timecode = seconds_to_timecode(timestamp_sec)

            display = frame.copy()
            frame_max_mse = 0.0
            frame_highest_lvl = "none"

            # Slicing loop: Calculate MSE strictly inside EACH box individually
            for (bx, by, bw, bh), merge_ct in merged_boxes:
                
                # Hard-clamp coordinates to screen boundaries
                x1 = max(0, min(int(bx), video_w - 1))
                y1 = max(0, min(int(by), video_h - 1))
                w  = max(1, min(int(bw), video_w - x1))
                h  = max(1, min(int(bh), video_h - y1))

                # Pull the difference map of *just this bounding box*
                box_diff_slice = gray_diff[y1 : y1+h, x1 : x1+w]
                box_mask_slice = clean_mask[y1 : y1+h, x1 : x1+w]

                active_pixels = box_diff_slice[box_mask_slice > 0]
                box_mse = float(np.mean(active_pixels ** 2)) if len(active_pixels) > 0 else 0.0
                box_level = classify_motion(box_mse)

                if box_mse > frame_max_mse:
                    frame_max_mse = box_mse
                    frame_highest_lvl = box_level

                # [FIX 2] Write isolated object row to CSV, saving ~5% of negative samples
                if box_level != "none" or random.random() < 0.05:
                    writer.writerow([
                        video_name, frame_idx, f"{timestamp_sec:.3f}", timecode, box_level, f"{box_mse:.2f}",
                        x1, y1, w, h, merge_ct
                    ])
                    logged_count += 1

                cv2.rectangle(display, (x1, y1), (x1 + w, y1 + h), LEVELS[box_level]["color"], 2)
                cv2.putText(display, f"{box_level.upper()} ({box_mse:.1f})", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, LEVELS[box_level]["color"], 1)

            mse_history.append(frame_max_mse)
            fps_history.append(1.0 / max(time.time() - t0, 1e-6))

            # Master UI Panel
            ui_info = LEVELS[frame_highest_lvl]
            cv2.rectangle(display, (0, 0), (440, 110), (0, 0, 0), -1)
            cv2.putText(display, f"FRAME: {ui_info['label']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_info["color"], 2)
            cv2.putText(display, f"Max Box MSE: {frame_max_mse:.1f}   (Avg: {np.mean(mse_history):.1f})", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(display, f"Time: {timecode}   Boxes: {len(merged_boxes)}   Rows: {logged_count}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
            cv2.putText(display, f"Pipeline FPS: {np.mean(fps_history):.1f}", (10, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

            draw_mse_bar(display, frame_max_mse, frame_highest_lvl)

            cv2.imshow("MOG2 Clean Foreground", clean_mask)
            cv2.imshow("Motion Ground-Truth Logger", display)

            if calibrate and merged_boxes:
                print(f"[{timecode}] Max Box MSE: {frame_max_mse:6.1f} -> {frame_highest_lvl.upper()} | Active boxes: {len(merged_boxes)}")

            prev_gray = curr_gray
            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n── Logging Finished: {video_name} ────────────────────────")
    print(f"   Total Frames scanned : {frame_idx}")
    print(f"   Clean Box rows saved : {logged_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0=webcam, video file path, or folder")
    parser.add_argument("--calibrate", action="store_true", help="Print live box MSEs to terminal")
    args = parser.parse_args()

    source = args.source
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if source != "0" and Path(source).is_dir():
        videos = sorted([str(p) for p in Path(source).rglob("*") if p.suffix.lower() in VIDEO_EXTS])
        if not videos:
            print(f"[ERROR] No video files located inside '{source}'")
        else:
            print(f"[INFO] Batch processing {len(videos)} videos...\n")
            for i, v in enumerate(videos):
                print(f"\n▶ [{i+1}/{len(videos)}] Processing: {Path(v).name}")
                run(v, args.calibrate)
    else:
        run(source, args.calibrate)