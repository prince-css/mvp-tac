import os
import cv2
from pathlib import Path

# =========================
# CONFIG
# =========================
frames_folder = r"./../vision_reconstruction/20260304_180001/images/"         # folder containing frames
output_video = "output_video.mp4"   # output video file name
fps = 30                            # camera FPS

# Supported image extensions
image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# =========================
# LOAD FRAME FILES
# =========================
frame_paths = sorted(
    [p for p in Path(frames_folder).iterdir() if p.suffix.lower() in image_exts]
)

if not frame_paths:
    raise FileNotFoundError(f"No image frames found in folder: {frames_folder}")

# Read first frame to get size
first_frame = cv2.imread(str(frame_paths[0]))
if first_frame is None:
    raise ValueError(f"Could not read first frame: {frame_paths[0]}")

height, width = first_frame.shape[:2]

# =========================
# VIDEO WRITER
# =========================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# =========================
# WRITE FRAMES
# =========================
for frame_path in frame_paths:
    frame = cv2.imread(str(frame_path))
    if frame is None:
        print(f"Skipping unreadable frame: {frame_path}")
        continue

    # Resize if needed to match first frame size
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height))

    writer.write(frame)

writer.release()
print(f"Video saved as: {output_video}")