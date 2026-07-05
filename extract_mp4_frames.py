import os
import cv2

def extract_frames(video_path: str, out_dir: str, prefix: str = "frame", ext: str = "png"):
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out_path = os.path.join(out_dir, f"{prefix}_{i:06d}.{ext}")
        ok2 = cv2.imwrite(out_path, frame)
        if not ok2:
            raise RuntimeError(f"Failed to write frame to: {out_path}")

        i += 1

    cap.release()
    print(f"Done. Extracted {i} frames to: {out_dir}")

if __name__ == "__main__":
    extract_frames(
        video_path="./render.mp4",
        out_dir="./render_mp4_frames",
        prefix="frame",
        ext="png"  # or "jpg"
    )