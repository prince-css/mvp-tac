#!/usr/bin/env python3
"""
Segmented, trajectory-ordered, camera-only SfM (COLMAP) - Windows-safe + Logging
==============================================================================

Strategy B:
- Segment the sequence into depth passes using ext_ee_z (or tcp_z)
- Export ordered images per segment
- Run COLMAP SfM per segment using sequential matcher
- Write COLMAP stdout/stderr into seg_xx/colmap_log.txt

Windows execution:
- Calls COLMAP via: cmd.exe /c C:\COLMAP\COLMAP.bat <command> ...
- Does NOT require `colmap` on PATH
"""

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd


def safe_mkdir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)


def run_colmap(
    colmap_bat: Optional[Path],
    args: List[str],
    cwd: Optional[Path] = None,
    log_path: Optional[Path] = None
) -> None:
    """
    Run COLMAP and capture stdout/stderr into a log file (recommended on Windows).
    """
    if colmap_bat is None:
        cmd = ["colmap"] + args
    else:
        cmd = ["cmd.exe", "/c", str(colmap_bat)] + args

    print("\n>>", " ".join(cmd))

    if log_path is not None:
        safe_mkdir(log_path.parent)
        with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
            f.write("\n\n==============================\n")
            f.write("CMD: " + " ".join(cmd) + "\n")
            f.write("==============================\n")
            subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True, stdout=f, stderr=f)
    else:
        subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def pose_segments_by_z_steps(
    df: pd.DataFrame,
    z_col: str = "ext_ee_z",
    jump_thresh_m: float = 0.003,
    smooth_win: int = 11,
    min_len: int = 40,
) -> List[Tuple[int, int]]:
    """
    Segment dataframe indices into passes based on depth steps in z.
    """
    if z_col not in df.columns:
        raise ValueError(f"z_col '{z_col}' not found in CSV columns.")

    z = df[z_col].astype(float).to_numpy()
    z_s = pd.Series(z).rolling(window=smooth_win, center=True, min_periods=1).median().to_numpy()
    dz = np.abs(np.diff(z_s))

    cut_points = (np.where(dz > jump_thresh_m)[0] + 1).tolist()
    boundaries = [0] + cut_points + [len(df)]

    segments: List[Tuple[int, int]] = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if (b - a) >= min_len:
            segments.append((a, b))

    if not segments:
        segments = [(0, len(df))]

    return segments


def export_segment_images(
    df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
    seg: Tuple[int, int],
    pad: int = 0,
    every_n: int = 1,
) -> int:
    """
    Copy images for segment [a,b) into out_dir as sequential 000000.jpg, ...
    """
    a, b = seg
    a2 = max(0, a - pad)
    b2 = min(len(df), b + pad)

    safe_mkdir(out_dir)
    kept = 0

    for j in range(a2, b2):
        if every_n > 1 and ((j - a2) % every_n) != 0:
            continue

        fname = str(df.loc[j, "image_file"])
        src = images_dir / fname

        # Fallbacks if you renamed/cropped to *_circle.png
        if not src.exists():
            base = Path(fname).stem            # e.g., "frame_000123"
            cand1 = images_dir / f"{base}_circle.png"
            cand2 = images_dir / f"{base}_circle.jpg"
            cand3 = images_dir / f"{base}.png"  # if you also saved as png without suffix
            if cand1.exists():
                src = cand1
            elif cand2.exists():
                src = cand2
            elif cand3.exists():
                src = cand3
            else:
                continue

        dst = out_dir / f"{kept:06d}.png"
        shutil.copy2(src, dst)
        kept += 1

    return kept


def colmap_sparse_sfm(
    colmap_bat: Optional[Path],
    proj_dir: Path,
    images_dir: Path,
    camera_model: str,
    overlap: int,
    disable_loop_detection: bool = True,
) -> Path:
    """
    Run COLMAP sparse SfM using sequential matcher.
    """
    safe_mkdir(proj_dir)
    db_path = proj_dir / "database.db"
    sparse_dir = proj_dir / "sparse"
    safe_mkdir(sparse_dir)

    log_path = proj_dir / "colmap_log.txt"

    # Feature extraction (CPU)
    run_colmap(colmap_bat, [
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.use_gpu", "0",
    ], log_path=log_path)

    # Sequential matching (CPU)
    match_args = [
        "sequential_matcher",
        "--database_path", str(db_path),
        "--SequentialMatching.overlap", str(overlap),
        "--FeatureMatching.use_gpu", "0",
        "--FeatureMatching.guided_matching", "1",
    ]
    if disable_loop_detection:
        match_args += ["--SequentialMatching.loop_detection", "0"]
    run_colmap(colmap_bat, match_args, log_path=log_path)

    # Mapping
    run_colmap(colmap_bat, [
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--output_path", str(sparse_dir),
    ], log_path=log_path)

    model0 = sparse_dir / "0"
    if model0.exists():
        return model0

    candidates = [p for p in sparse_dir.iterdir() if p.is_dir()]
    if not candidates:
        raise RuntimeError("COLMAP mapper produced no sparse models (SfM failed).")
    return sorted(candidates)[0]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--session", type=str, required=True,
                    help="Session folder containing records.csv and images/")
    ap.add_argument("--out", type=str, default=None,
                    help="Output folder. Default: <session>/colmap_segmented")
    ap.add_argument("--images-subdir", type=str, default="images")
    ap.add_argument("--csv-name", type=str, default="records.csv")

    ap.add_argument("--colmap-bat", type=str, default=r"C:\COLMAP\COLMAP.bat",
                    help=r'Path to COLMAP.bat (default: C:\COLMAP\COLMAP.bat).')

    # Segmentation
    ap.add_argument("--z-col", type=str, default="ext_ee_z")
    ap.add_argument("--jump-mm", type=float, default=3.0)
    ap.add_argument("--smooth-win", type=int, default=11)
    ap.add_argument("--min-len", type=int, default=40)
    ap.add_argument("--pad", type=int, default=10)
    ap.add_argument("--every-n", type=int, default=1)

    # COLMAP
    ap.add_argument("--overlap", type=int, default=25)
    ap.add_argument("--camera-model", type=str, default="OPENCV")
    ap.add_argument("--enable-loop-detection", action="store_true")

    args = ap.parse_args()

    session = Path(args.session).resolve()
    images_dir = session / args.images_subdir
    csv_path = session / args.csv_name

    if not images_dir.exists():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    colmap_bat = Path(args.colmap_bat)
    if not colmap_bat.exists():
        raise FileNotFoundError(f"COLMAP.bat not found: {colmap_bat}")

    out_root = Path(args.out).resolve() if args.out else (session / "colmap_segmented")
    seg_root = out_root / "segments"

    # Clean output
    if out_root.exists():
        shutil.rmtree(out_root)
    safe_mkdir(seg_root)

    df = pd.read_csv(csv_path)
    required_cols = {"image_file", args.z_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    jump_thresh_m = float(args.jump_mm) / 1000.0

    segments = pose_segments_by_z_steps(
        df=df,
        z_col=args.z_col,
        jump_thresh_m=jump_thresh_m,
        smooth_win=max(1, args.smooth_win),
        min_len=max(10, args.min_len),
    )

    print(f"[Info] Found {len(segments)} segment(s).")
    print("Segments:", segments)

    summary_rows = []

    for k, seg in enumerate(segments):
        a, b = seg
        seg_dir = seg_root / f"seg_{k:02d}"
        ordered_dir = seg_dir / "images_ordered"

        kept = export_segment_images(
            df=df,
            images_dir=images_dir,
            out_dir=ordered_dir,
            seg=seg,
            pad=max(0, args.pad),
            every_n=max(1, args.every_n),
        )

        if kept < 20:
            print(f"[WARN] seg_{k:02d}: only {kept} images; skipping.")
            summary_rows.append({
                "segment": k, "row_start": a, "row_end": b,
                "kept_images": kept, "sfm_ok": False,
                "sparse_model": ""
            })
            continue

        try:
            sparse_model = colmap_sparse_sfm(
                colmap_bat=colmap_bat,
                proj_dir=seg_dir,
                images_dir=ordered_dir,
                camera_model=args.camera_model,
                overlap=args.overlap,
                disable_loop_detection=(not args.enable_loop_detection),
            )
            summary_rows.append({
                "segment": k, "row_start": a, "row_end": b,
                "kept_images": kept, "sfm_ok": True,
                "sparse_model": str(sparse_model)
            })
            print(f"[OK] seg_{k:02d}: sparse model at {sparse_model}")

        except Exception as e:
            print(f"[ERROR] seg_{k:02d}: SfM failed: {e}")
            summary_rows.append({
                "segment": k, "row_start": a, "row_end": b,
                "kept_images": kept, "sfm_ok": False,
                "sparse_model": ""
            })

    summary = pd.DataFrame(summary_rows)
    summary_path = out_root / "summary_segments.csv"
    summary.to_csv(summary_path, index=False)

    print(f"\n[Done] Summary saved: {summary_path}")
    print(f"Check logs at: {seg_root}\\seg_00\\colmap_log.txt")
    print(r'To open GUI:  & "C:\COLMAP\COLMAP.bat" gui')


if __name__ == "__main__":
    main()