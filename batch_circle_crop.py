import argparse
import json
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_circle_data(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # NEW format
    if "cx" in data and "cy" in data and "radius" in data:
        return int(data["cx"]), int(data["cy"]), int(data["radius"])

    # OLD format
    if "circle" in data:
        c = data["circle"]
        return int(c["cx"]), int(c["cy"]), int(c["radius"])

    raise ValueError("Invalid circle_data.json format. Expected keys: (cx, cy, radius) or circle:{cx,cy,radius}")

def circle_bbox(cx, cy, r):
    return cx - r, cy - r, cx + r, cy + r

def clamp_bbox(x0, y0, x1, y1, w, h):
    x0c = max(0, x0)
    y0c = max(0, y0)
    x1c = min(w - 1, x1)
    y1c = min(h - 1, y1)
    return x0c, y0c, x1c, y1c

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", required=True, help="Folder with images to crop")
    parser.add_argument("--out_dir", required=True, help="Output folder")
    parser.add_argument("--data", required=True, help="circle_data.json created by circle_draw.py")
    parser.add_argument("--save_bbox_crop", action="store_true", help="Also save tight bbox crop (no transparency)")
    args = parser.parse_args()

    cx, cy, r = load_circle_data(args.data)

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    circ_dir = out_dir / "circle_png"
    ensure_dir(circ_dir)

    bbox_dir = out_dir / "bbox_crop"
    if args.save_bbox_crop:
        ensure_dir(bbox_dir)

    files = [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not files:
        print(f"No images found in: {in_dir}")
        return

    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"Skipping unreadable: {p.name}")
            continue

        h, w = img.shape[:2]

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, thickness=-1)

        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = mask  # alpha

        x0, y0, x1, y1 = circle_bbox(cx, cy, r)
        x0c, y0c, x1c, y1c = clamp_bbox(x0, y0, x1, y1, w, h)

        circ_crop = bgra[y0c:y1c+1, x0c:x1c+1]
        out_path = circ_dir / f"{p.stem}_circle.png"
        cv2.imwrite(str(out_path), circ_crop)

        if args.save_bbox_crop:
            bbox_crop = img[y0c:y1c+1, x0c:x1c+1]
            out_path2 = bbox_dir / f"{p.stem}_bbox.png"
            cv2.imwrite(str(out_path2), bbox_crop)

        print(f"Saved: {p.name} -> {out_path.name}")

    print("Done.")

if __name__ == "__main__":
    main()
