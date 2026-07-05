import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_force_from_filename(name: str):
    base = Path(name).stem
    m = re.search(r"([-+]?\d+(?:[p\.]\d+)?)[ ]*[nN]", base)
    if not m:
        return None
    return float(m.group(1).replace("p", "."))


def valid_mask_from_cropped(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        return (alpha > 0).astype(np.uint8) * 255

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    return (gray > 0).astype(np.uint8) * 255


def compute_rgb_sum(img):
    """
    Compute RGB sum intensity as float32.
    """
    if img.ndim == 3 and img.shape[2] >= 3:
        B = img[:, :, 0].astype(np.float32)
        G = img[:, :, 1].astype(np.float32)
        R = img[:, :, 2].astype(np.float32)
        return R + G + B
    else:
        return img.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", required=True, help="Folder containing cropped images")
    parser.add_argument("--out_dir", default="output_from_cropped", help="Output folder")
    parser.add_argument("--out_csv", default="g2_force.csv", help="CSV filename")
    parser.add_argument("--recursive", action="store_true", help="Search subfolders too")
    parser.add_argument("--baseline", required=True,
                        help="Path to zero-force baseline image")
    parser.add_argument("--save_g2_normalized", action="store_true",
                        help="Save G2 as normalized PNG for visualization")
    args = parser.parse_args()

    in_dir = Path(args.in_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    baseline_path = Path(args.baseline).resolve()

    I_dir = out_root / "I_images"
    G2_dir = out_root / "G2_images"
    I_dir.mkdir(parents=True, exist_ok=True)
    G2_dir.mkdir(parents=True, exist_ok=True)

    print("\n==============================")
    print("✅ PHOTOELASTIC G2 ANALYSIS")
    print(f"Input folder : {in_dir}")
    print(f"Baseline     : {baseline_path}")
    print("==============================\n")

    if not baseline_path.exists():
        print("❌ Baseline image not found.")
        return

    # Load baseline
    baseline_img = cv2.imread(str(baseline_path), cv2.IMREAD_UNCHANGED)
    if baseline_img is None:
        print("❌ Could not read baseline image.")
        return

    baseline_I = compute_rgb_sum(baseline_img)

    # Find images
    if args.recursive:
        candidates = [p for p in in_dir.rglob("*") if p.is_file()]
    else:
        candidates = [p for p in in_dir.iterdir() if p.is_file()]

    files = sorted([p for p in candidates if p.suffix.lower() in IMAGE_EXTS])

    if len(files) == 0:
        print("❌ No image files found.")
        return

    rows = []

    for i, p in enumerate(files, start=1):
        print(f"\n[{i}/{len(files)}] Processing: {p.name}")

        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            print("  ❌ Could not read file. Skipping.")
            continue

        mask = valid_mask_from_cropped(img)

        # Compute RGB sum intensity
        I = compute_rgb_sum(img)

        # Baseline subtraction
        if baseline_I.shape != I.shape:
            print("  ❌ Baseline shape mismatch. Skipping.")
            continue

        I_delta = I - baseline_I

        # Compute gradients
        grad_x = cv2.Sobel(I_delta, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(I_delta, cv2.CV_64F, 0, 1, ksize=3)

        G2 = grad_x**2 + grad_y**2

        # Apply mask
        G2_masked = G2.copy()
        G2_masked[mask == 0] = 0

        vals = G2_masked[mask > 0]
        mean_g2 = float(np.mean(vals)) if vals.size else float("nan")

        force_n = parse_force_from_filename(p.name)

        # Save I_delta
        I_masked = I_delta.copy()
        I_masked[mask == 0] = 0
        cv2.imwrite(str(I_dir / f"{p.stem}_I_delta.tiff"),
                    I_masked.astype(np.float32))

        # Save G2
        if args.save_g2_normalized:
            G2_vis = cv2.normalize(G2_masked, None, 0, 255,
                                   cv2.NORM_MINMAX).astype(np.uint8)
            cv2.imwrite(str(G2_dir / f"{p.stem}_G2.png"), G2_vis)
        else:
            cv2.imwrite(str(G2_dir / f"{p.stem}_G2.tiff"),
                        G2_masked.astype(np.float32))

        print(f"  📌 Force={force_n} | Mean G2={mean_g2:.4e}")

        rows.append({
            "filename": p.name,
            "force_n": force_n,
            "g_square_mean": mean_g2
        })

    # Save CSV
    csv_path = out_root / args.out_csv
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("\n==============================")
    print(f"✅ Analysis complete.")
    print(f"CSV saved: {csv_path}")
    print("==============================\n")


if __name__ == "__main__":
    main()