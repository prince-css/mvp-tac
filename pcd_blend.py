import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# ============================================================
# Pose-based cylinder wall panorama (donut mask + splat blending)
# ============================================================

# -----------------------------
# CONFIG (edit these)
# -----------------------------
SESSION_DIR = r"C:\Users\rakib\Downloads\cad_models\cad_models\material\g_square\vision_reconstruction\20260304_180001"
CSV_NAME = "records.csv"
IMAGES_SUBDIR = "images"
USE_CIRCLE_SUFFIX = True

# IMPORTANT: Choose pose source
# "ext" uses ext_ee_* (recommended if camera/sensor is offset 120mm from TCP)
# "tcp" uses tcp_*
POSE_SOURCE = "ext"   # "ext" or "tcp"

# Cylinder geometry
CYL_RADIUS_M = 0.058                 # 58 mm
AXIS = np.array([0.0, 0.0, 1.0])      # cylinder axis = base Z

# Camera intrinsics (you said ~30 deg; keep it)
FOV_DEG = 30.0

# Panorama resolution
PANO_W = 2800
PANO_H = 1800

# Sampling
FRAME_STEP = 3            # use every Nth frame
PIXEL_STEP = 4            # use every Nth pixel (increase if slow)

# Donut mask (wall-only pixels) ratios of min(W,H)
DONUT_R_OUTER = 0.48
DONUT_R_INNER = 0.35      # tune 0.30–0.45 (higher excludes distal/floor)

# Splat blending kernel
USE_SPLAT_3x3 = True

# Optional hole inpainting
INPAINT_HOLES = True
INPAINT_RADIUS = 3

# -----------------------------
def find_image_path(images_dir: Path, fname_from_csv: str, use_circle_suffix: bool):
    p = images_dir / fname_from_csv
    if p.exists():
        return p
    base = Path(fname_from_csv).stem
    candidates = []
    if use_circle_suffix:
        candidates += [
            images_dir / f"{base}_circle.png",
            images_dir / f"{base}_circle.jpg",
            images_dir / f"{base}_circle.jpeg",
        ]
    candidates += [
        images_dir / f"{base}.png",
        images_dir / f"{base}.jpg",
        images_dir / f"{base}.jpeg",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

def make_intrinsics(W, H, fov_deg):
    fx = (W / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    fy = fx
    cx, cy = W / 2.0, H / 2.0
    return fx, fy, cx, cy

def pose_from_row(row, pose_source: str) -> np.ndarray:
    if pose_source == "ext":
        t = np.array([row.ext_ee_x, row.ext_ee_y, row.ext_ee_z], dtype=float)
        rotvec = np.array([row.ext_ee_rx, row.ext_ee_ry, row.ext_ee_rz], dtype=float)
    elif pose_source == "tcp":
        t = np.array([row.tcp_x, row.tcp_y, row.tcp_z], dtype=float)
        rotvec = np.array([row.tcp_rx, row.tcp_ry, row.tcp_rz], dtype=float)
    else:
        raise ValueError("POSE_SOURCE must be 'ext' or 'tcp'.")

    rot = R.from_rotvec(rotvec).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = t
    return T

def intersect_ray_cylinder(o, d, c0, a, Rr):
    # Ray: o + t d. Cylinder: axis direction a (unit) through point c0, radius Rr.
    dp = d - np.dot(d, a) * a
    op = (o - c0) - np.dot(o - c0, a) * a

    A = np.dot(dp, dp)
    if A < 1e-12:
        return None
    B = 2.0 * np.dot(dp, op)
    C = np.dot(op, op) - Rr * Rr

    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    s = np.sqrt(disc)

    t1 = (-B - s) / (2 * A)
    t2 = (-B + s) / (2 * A)
    ts = [t for t in (t1, t2) if t > 1e-6]
    if not ts:
        return None
    return min(ts)

def main():
    session = Path(SESSION_DIR)
    csv_path = session / CSV_NAME
    images_dir = session / IMAGES_SUBDIR

    df = pd.read_csv(csv_path)
    df_sub = df.iloc[::max(1, FRAME_STEP)].reset_index(drop=True)

    # Load one image to get size
    p0 = None
    for i in range(min(30, len(df_sub))):
        p0 = find_image_path(images_dir, df_sub.loc[i, "image_file"], USE_CIRCLE_SUFFIX)
        if p0 is not None:
            break
    if p0 is None:
        raise FileNotFoundError("No image found. Check IMAGES_SUBDIR and naming.")

    img0 = cv2.imread(str(p0), cv2.IMREAD_COLOR)
    if img0 is None:
        raise RuntimeError(f"Failed to read: {p0}")
    H, W = img0.shape[:2]
    fx, fy, cx, cy = make_intrinsics(W, H, FOV_DEG)

    a = AXIS / np.linalg.norm(AXIS)

    # Build poses
    Ts_ext = []
    Ts_tcp = []
    cam_ext = []
    cam_tcp = []

    for _, row in df_sub.iterrows():
        T_ext = pose_from_row(row, "ext")
        T_tcp = pose_from_row(row, "tcp")
        Ts_ext.append(T_ext)
        Ts_tcp.append(T_tcp)
        cam_ext.append(T_ext[:3, 3])
        cam_tcp.append(T_tcp[:3, 3])

    cam_ext = np.asarray(cam_ext)
    cam_tcp = np.asarray(cam_tcp)

    # Diagnostic: compare orbit radii of TCP vs EXT
    tcp_center = np.median(cam_tcp[:, :2], axis=0)
    ext_center = np.median(cam_ext[:, :2], axis=0)
    tcp_r = np.median(np.linalg.norm(cam_tcp[:, :2] - tcp_center[None, :], axis=1)) * 1000
    ext_r = np.median(np.linalg.norm(cam_ext[:, :2] - ext_center[None, :], axis=1)) * 1000
    print(f"[Diag] Median TCP orbit radius  ≈ {tcp_r:.2f} mm")
    print(f"[Diag] Median EXT orbit radius  ≈ {ext_r:.2f} mm")
    print(f"[Info] Using POSE_SOURCE = {POSE_SOURCE}")
    print(f"[Info] Cylinder radius R = {CYL_RADIUS_M*1000:.2f} mm, axis = Z")

    # Choose the pose set for projection
    Ts = Ts_ext if POSE_SOURCE == "ext" else Ts_tcp
    cam_pos = cam_ext if POSE_SOURCE == "ext" else cam_tcp

    # Cylinder axis point c0: start with median XY of chosen pose (robust)
    c0_xy = np.median(cam_pos[:, :2], axis=0)
    c0 = np.array([c0_xy[0], c0_xy[1], 0.0], dtype=float)
    cam_r = np.median(np.linalg.norm(cam_pos[:, :2] - c0_xy[None, :], axis=1)) * 1000
    print(f"[Info] Median camera XY dist from estimated axis ≈ {cam_r:.2f} mm")
    print(f"[Info] Cylinder axis point c0 (m): {c0}")

    # Donut pixel set (wall-only)
    us = np.arange(0, W, max(1, PIXEL_STEP))
    vs = np.arange(0, H, max(1, PIXEL_STEP))
    uu, vv = np.meshgrid(us, vs)
    uu = uu.reshape(-1)
    vv = vv.reshape(-1)

    rr = np.sqrt((uu - cx) ** 2 + (vv - cy) ** 2)
    r_outer = DONUT_R_OUTER * min(W, H)
    r_inner = DONUT_R_INNER * min(W, H)
    mask = (rr >= r_inner) & (rr <= r_outer)
    uu = uu[mask]
    vv = vv[mask]

    # Center weighting (helps blending)
    du = (uu - cx) / (W / 2.0)
    dv = (vv - cy) / (H / 2.0)
    rnorm = np.sqrt(du * du + dv * dv)
    w_pix = np.exp(-2.0 * rnorm * rnorm)

    # Splat kernel
    if USE_SPLAT_3x3:
        KERNEL = [
            (0, 0, 1.00),
            (-1, 0, 0.60), (1, 0, 0.60), (0, -1, 0.60), (0, 1, 0.60),
            (-1, -1, 0.30), (-1, 1, 0.30), (1, -1, 0.30), (1, 1, 0.30),
        ]
    else:
        KERNEL = [(0, 0, 1.0)]

    # -----------------------------
    # Pass 1: find z-range from valid hits
    # -----------------------------
    z_hits = []
    for i in range(len(df_sub)):
        T = Ts[i]
        o = T[:3, 3]
        Rwc = T[:3, :3]

        x = (uu - cx) / fx
        y = (vv - cy) / fy
        d_cam = np.stack([x, y, np.ones_like(x)], axis=1)
        d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
        d_world = (Rwc @ d_cam.T).T

        for k in range(d_world.shape[0]):
            t = intersect_ray_cylinder(o, d_world[k], c0, a, CYL_RADIUS_M)
            if t is None:
                continue
            p = o + t * d_world[k]
            z_hits.append(float(p[2]))

    if len(z_hits) < 300:
        print("[ERROR] Too few valid cylinder intersections from donut pixels.")
        print("Try:")
        print("  - increase DONUT_R_OUTER slightly (<=0.49)")
        print("  - decrease DONUT_R_INNER (e.g., 0.30) to include more wall pixels")
        print("  - verify POSE_SOURCE='ext' if camera is 120mm from TCP")
        return

    z_min = float(np.percentile(z_hits, 1))
    z_max = float(np.percentile(z_hits, 99))
    if abs(z_max - z_min) < 1e-6:
        z_min, z_max = float(min(z_hits)), float(max(z_hits))
    print(f"[Info] z-range for panorama: {z_min:.4f} to {z_max:.4f} (m)")

    # -----------------------------
    # Pass 2: accumulate panorama
    # -----------------------------
    pano_rgb = np.zeros((PANO_H, PANO_W, 3), dtype=np.float64)
    pano_w = np.zeros((PANO_H, PANO_W), dtype=np.float64)

    hits_total = 0
    hits_written = 0

    for i in range(len(df_sub)):
        row = df_sub.iloc[i]
        img_path = find_image_path(images_dir, row["image_file"], USE_CIRCLE_SUFFIX)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        cols = img[vv, uu, ::-1].astype(np.float64) / 255.0  # BGR->RGB

        T = Ts[i]
        o = T[:3, 3]
        Rwc = T[:3, :3]

        x = (uu - cx) / fx
        y = (vv - cy) / fy
        d_cam = np.stack([x, y, np.ones_like(x)], axis=1)
        d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
        d_world = (Rwc @ d_cam.T).T

        for k in range(d_world.shape[0]):
            t = intersect_ray_cylinder(o, d_world[k], c0, a, CYL_RADIUS_M)
            if t is None:
                continue
            hits_total += 1

            p = o + t * d_world[k]
            theta = np.arctan2(p[1] - c0[1], p[0] - c0[0])  # [-pi, pi]

            u = int((theta + np.pi) / (2 * np.pi) * (PANO_W - 1))
            v = int((p[2] - z_min) / (z_max - z_min) * (PANO_H - 1))

            if 0 <= u < PANO_W and 0 <= v < PANO_H:
                w = float(w_pix[k])
                color = cols[k]

                for du_i, dv_i, kw in KERNEL:
                    u2 = u + du_i
                    v2 = v + dv_i
                    if 0 <= u2 < PANO_W and 0 <= v2 < PANO_H:
                        ww = w * kw
                        pano_rgb[v2, u2, :] += ww * color
                        pano_w[v2, u2] += ww

                hits_written += 1

        if i % 10 == 0:
            print(f"Accumulated frame {i}/{len(df_sub)}")

    print(f"[Info] hits_total={hits_total:,} hits_written={hits_written:,}")
    print(f"[Info] pano weight min/max={pano_w.min():.6f}/{pano_w.max():.6f}")

    pano = pano_rgb / np.maximum(pano_w[..., None], 1e-8)
    pano_u8 = (pano * 255.0).clip(0, 255).astype(np.uint8)

    # hole mask
    holes = (pano_w <= 1e-12).astype(np.uint8) * 255

    if INPAINT_HOLES:
        pano_bgr = cv2.cvtColor(pano_u8, cv2.COLOR_RGB2BGR)
        pano_inp = cv2.inpaint(pano_bgr, holes, INPAINT_RADIUS, cv2.INPAINT_TELEA)
        pano_u8 = cv2.cvtColor(pano_inp, cv2.COLOR_BGR2RGB)

    # weight visualization
    w_vis = (pano_w / (pano_w.max() + 1e-12) * 255.0).clip(0, 255).astype(np.uint8)
    w_color = cv2.applyColorMap(w_vis, cv2.COLORMAP_TURBO)

    out_rgb = session / "pano_rgb.png"
    out_w = session / "pano_weight.png"
    out_mask = session / "pano_mask.png"

    cv2.imwrite(str(out_rgb), cv2.cvtColor(pano_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_w), w_color)
    cv2.imwrite(str(out_mask), cv2.cvtColor(holes, cv2.COLOR_GRAY2BGR))

    print(f"[Done] Saved: {out_rgb}")
    print(f"[Done] Saved: {out_w}")
    print(f"[Done] Saved: {out_mask}")
    print("\nIf pano looks smeared:")
    print("  - tighten donut to wall: increase DONUT_R_INNER (e.g., 0.40)")
    print("  - increase PANO_W/PANO_H")
    print("If pano_weight is sparse:")
    print("  - decrease DONUT_R_INNER (e.g., 0.30)")
    print("  - verify POSE_SOURCE='ext' (camera at sensor tip)")

if __name__ == "__main__":
    main()