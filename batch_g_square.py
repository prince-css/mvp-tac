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
    # PNG with alpha channel
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        return (alpha > 0).astype(np.uint8) * 255

    # Otherwise assume black background outside ROI
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    return (gray > 0).astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", required=True, help="Folder containing cropped images")
    parser.add_argument("--out_dir", default="output_from_cropped", help="Output folder")
    parser.add_argument("--out_csv", default="g2_force.csv", help="CSV filename")
    parser.add_argument("--recursive", action="store_true", help="Search subfolders too")
    parser.add_argument("--save_g2_normalized", action="store_true",
                        help="Save G2 as normalized PNG for visualization (default saves raw float TIFF)")
    args = parser.parse_args()

    in_dir = Path(args.in_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    I_dir = out_root / "I_images"
    G2_dir = out_root / "G2_images"
    I_dir.mkdir(parents=True, exist_ok=True)
    G2_dir.mkdir(parents=True, exist_ok=True)

    print("\n==============================")
    print("✅ DEBUG RUN STARTED")
    print(f"Input folder : {in_dir}")
    print(f"Output folder: {out_root}")
    print(f"Recursive    : {args.recursive}")
    print("==============================\n")

    if not in_dir.exists():
        print(f"❌ Input folder does NOT exist: {in_dir}")
        return

    # Find images
    if args.recursive:
        candidates = [p for p in in_dir.rglob("*") if p.is_file()]
    else:
        candidates = [p for p in in_dir.iterdir() if p.is_file()]

    files = [p for p in candidates if p.suffix.lower() in IMAGE_EXTS]
    files = sorted(files)

    print(f"Found {len(candidates)} total files in folder.")
    print(f"Found {len(files)} image files with extensions: {sorted(IMAGE_EXTS)}")

    if len(files) == 0:
        print("\n❌ No images found. Common causes:")
        print("- Wrong folder path")
        print("- Images are in subfolders (use --recursive)")
        print("- Extensions not in the allowed list (add them)")
        print("- You are running from a different working directory than you think\n")
        return

    # Process
    rows = []
    processed = 0

    for i, p in enumerate(files, start=1):
        print(f"\n[{i}/{len(files)}] Reading: {p.name}")

        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            print("  ❌ OpenCV could not read this file. Skipping.")
            continue

        print(f"  ✅ Image shape: {img.shape}, dtype={img.dtype}")

        mask = valid_mask_from_cropped(img)

        # Convert to intensity I using GREEN channel only
        if img.ndim == 3 and img.shape[2] == 4:
            # BGRA → take green channel
            I = img[:, :, 1]
        elif img.ndim == 3:
            # BGR → take green channel
            I = img[:, :, 1]
        else:
            # Already single-channel
            I = img

        # Compute G2
        grad_x = cv2.Sobel(I, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(I, cv2.CV_64F, 0, 1, ksize=3)
        G2 = grad_x**2 + grad_y**2


        vals = G2[mask > 0]
        mean_g2 = float(np.mean(vals)) if vals.size else float("nan")

        force_n = parse_force_from_filename(p.name)

        # Save I
        I_masked = I.copy()
        I_masked[mask == 0] = 0
        I_out = I_dir / f"{p.stem}_I.png"
        cv2.imwrite(str(I_out), I_masked)
        print(f"  ✅ Saved I:  {I_out.name}")

        # Save I as colored (website-style visualization)
        I_norm = cv2.normalize(I_masked.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        I_color = cv2.applyColorMap(I_norm, cv2.COLORMAP_JET)
        I_out2 = I_dir / f"{p.stem}_I_jet.png"
        cv2.imwrite(str(I_out2), I_color)

        # Save G2
        if args.save_g2_normalized:
            G2_masked = G2.copy()
            G2_masked[mask == 0] = 0
            G2_vis = cv2.normalize(G2_masked, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            G2_out = G2_dir / f"{p.stem}_G2.png"
            cv2.imwrite(str(G2_out), G2_vis)
            print(f"  ✅ Saved G2 (normalized PNG): {G2_out.name}")

            # Website-style colored visualization (jet)
            G2_norm = cv2.normalize(G2_masked, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            G2_color = cv2.applyColorMap(G2_norm, cv2.COLORMAP_JET)
            cv2.imwrite(str(G2_dir / f"{p.stem}_G2_jet.png"), G2_color)
        else:
            G2_masked = G2.copy()
            G2_masked[mask == 0] = 0
            G2_out = G2_dir / f"{p.stem}_G2.tiff"
            cv2.imwrite(str(G2_out), G2_masked.astype(np.float32))
            print(f"  ✅ Saved G2 (raw float TIFF): {G2_out.name}")

        rows.append({"filename": p.name, "force_n": force_n, "g_square_mean": mean_g2})
        print(f"  📌 force={force_n} | mean G2={mean_g2:.3e}")

        processed += 1

    # Save CSV
    csv_path = out_root / args.out_csv
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print("\n==============================")
    print(f"✅ Processed {processed}/{len(files)} images.")
    print(f"✅ Saved CSV: {csv_path}")
    print(f"✅ Output I folder : {I_dir}")
    print(f"✅ Output G2 folder: {G2_dir}")
    print("==============================\n")


if __name__ == "__main__":
    main()
