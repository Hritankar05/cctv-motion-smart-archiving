import os
import cv2
import json
import uuid
import shutil
import subprocess
import threading
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

class SmartStorageManager:
    def __init__(self, output_dir="live_archive", fps=25.0, max_chunk_seconds=10):
        self.out_dir = Path(output_dir)
        self.events_dir = self.out_dir / "events"
        self.temp_base_dir = self.out_dir / "temp_buffers"
        
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.temp_base_dir.mkdir(parents=True, exist_ok=True)
        
        self.fps = fps
        self.max_chunk_frames = int(fps * max_chunk_seconds)
        self.timeline = []
        
        # State Variables
        self.is_recording = False
        self.current_event_frames = 0
        self.current_event_max_intensity = -1
        self.event_start_time = None
        self.current_temp_dir = None
        
        self.static_start_time = None
        self.static_snapshot_saved = False
        self.static_patience = int(fps * 1.5)  # 1.5 seconds of patience before declaring static
        self.no_motion_counter = 0

        self.quality_map = {2: 18, 1: 28, 0: 38}
        self.intensity_names = {2: "HIGH", 1: "MEDIUM", 0: "LOW"}

    def _get_timestamp(self):
        return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def _start_new_event_chunk(self):
        """Initializes a new isolated buffer folder for the current chunk."""
        self.event_start_time = self._get_timestamp()
        self.current_temp_dir = self.temp_base_dir / f"buffer_{uuid.uuid4().hex[:8]}"
        self.current_temp_dir.mkdir(parents=True, exist_ok=True)
        self.current_event_frames = 0
        self.current_event_max_intensity = -1

    def update(self, frame, detections):
        """Call this every frame with your tracked detections."""
        has_motion = len(detections) > 0

        if has_motion:
            self.no_motion_counter = 0
            frame_max_intensity = max([int(np.argmax(probs)) for _, probs, _ in detections])
            
            if not self.is_recording:
                # ── TRANSITION: STATIC -> MOTION ──
                self.is_recording = True
                self._start_new_event_chunk()
                
                if self.static_snapshot_saved and self.timeline:
                    self.timeline[-1]["end_time"] = self._get_timestamp()
            
            # Track highest intensity seen in this chunk
            if frame_max_intensity > self.current_event_max_intensity:
                self.current_event_max_intensity = frame_max_intensity

            # Buffer frame
            cv2.imwrite(str(self.current_temp_dir / f"{self.current_event_frames:06d}.jpg"), frame)
            self.current_event_frames += 1

            # ── CHUNKING: Prevent infinite buffering ──
            if self.current_event_frames >= self.max_chunk_frames:
                self._dispatch_compiler()
                self._start_new_event_chunk() # Seamlessly start next chunk

        else:
            self.no_motion_counter += 1
            
            if self.is_recording and self.no_motion_counter >= self.static_patience:
                # ── TRANSITION: MOTION -> STATIC ──
                self._dispatch_compiler()
                self.is_recording = False
                self.static_snapshot_saved = False
                self.static_start_time = self._get_timestamp()

            if not self.is_recording and not self.static_snapshot_saved:
                ts = self._get_timestamp()
                snap_name = f"static_{ts}.jpg"
                cv2.imwrite(str(self.events_dir / snap_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                
                self.timeline.append({
                    "type": "STATIC",
                    "file": snap_name,
                    "start_time": ts,
                    "end_time": "..." 
                })
                self.static_snapshot_saved = True

    def _dispatch_compiler(self):
        """Sends the buffer to a background thread to prevent camera lag."""
        if self.current_event_frames == 0 or not self.current_temp_dir: 
            return
        
        # Package data for the thread
        buffer_dir = self.current_temp_dir
        intensity = max(0, self.current_event_max_intensity) # Fallback to 0 if no intensity logged
        start_time = self.event_start_time
        frame_count = self.current_event_frames
        
        # Launch thread
        compiler_thread = threading.Thread(
            target=self._ffmpeg_worker, 
            args=(buffer_dir, intensity, start_time, frame_count)
        )
        compiler_thread.start()

    def _ffmpeg_worker(self, buffer_dir, intensity, start_time, frame_count):
        """Runs in the background, compiles the MP4, and cleans up the buffer."""
        crf_value = self.quality_map[intensity]
        intensity_name = self.intensity_names[intensity]
        out_filename = f"event_{intensity_name}_{start_time}.mp4"
        out_filepath = self.events_dir / out_filename
        
        cmd = [
            "ffmpeg", "-y", "-framerate", str(self.fps),
            "-i", str(buffer_dir / "%06d.jpg"),
            "-c:v", "libx264", "-crf", str(crf_value),
            "-pix_fmt", "yuv420p", str(out_filepath)
        ]
        
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Append to timeline safely
        end_time = (datetime.strptime(start_time, "%Y-%m-%d_%H-%M-%S") + 
                    timedelta(seconds=frame_count / self.fps)).strftime("%Y-%m-%d_%H-%M-%S")
        
        self.timeline.append({
            "type": f"MOTION_{intensity_name}",
            "file": out_filename,
            "start_time": start_time,
            "end_time": end_time,
            "crf_quality": crf_value
        })
        
        # Cleanup temp folder
        shutil.rmtree(buffer_dir, ignore_errors=True)
        self._save_timeline()
        print(f"[STORAGE] Processed live chunk: {out_filename}")

    def _save_timeline(self):
        with open(self.out_dir / "timeline.json", "w") as f:
            json.dump(self.timeline, f, indent=4)

    def close(self):
        if self.is_recording:
            self._dispatch_compiler()
        elif self.timeline and self.timeline[-1]["type"] == "STATIC":
            self.timeline[-1]["end_time"] = self._get_timestamp()
            
        self._save_timeline()