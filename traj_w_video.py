import os
import cv2
from flask import session
import numpy as np
import pandas as pd
import open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# -----------------------------
# CONFIG
# -----------------------------
SESSION_DIR = r"C:\Users\rakib\Downloads\cad_models\cad_models\material\g_square\vision_reconstruction\20260304_180001"
CSV_NAME = "records.csv"
IMAGES_SUBDIR = "images"
USE_CIRCLE_SUFFIX = True

EVERY_N_FRAME = 5          # use every Nth frame
PIXEL_STRIDE = 3          # sample every N pixels in the image (bigger = faster)
PLANE_DEPTH = 0.030         # meters in front of camera where we place the "image plane"
PLANE_WIDTH_M = 0.030       # physical width of the placed image (meters)
MAX_FRAMES = 200           # cap to avoid huge point cloud
Z_EXAGGERATION = 012.0   # 1.0 = real scale, 5.0 makes 10mm look like 50mm
Z_REF = None           # keep None to use the first frame as reference

# If you later have hand-eye, put it here; for now identity
T_EXT_TO_CAM = np.eye(4)

# -----------------------------
def pose_from_ext(row):
    t = np.array([row.ext_ee_x, row.ext_ee_y, row.ext_ee_z], dtype=float)
    rot = R.from_rotvec([row.ext_ee_rx, row.ext_ee_ry, row.ext_ee_rz]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = t
    return T

def find_image_path(images_dir: Path, fname_from_csv: str, use_circle_suffix: bool):
    p = images_dir / fname_from_csv
    if p.exists():
        return p
    base = Path(fname_from_csv).stem
    candidates = []
    if use_circle_suffix:
        candidates += [images_dir / f"{base}_circle.png",
                       images_dir / f"{base}_circle.jpg",
                       images_dir / f"{base}_circle.jpeg"]
    candidates += [images_dir / f"{base}.png",
                   images_dir / f"{base}.jpg",
                   images_dir / f"{base}.jpeg"]
    for c in candidates:
        if c.exists():
            return c
    return None

def main():
    session = Path(SESSION_DIR)
    df = pd.read_csv(session / CSV_NAME)
    images_dir = session / IMAGES_SUBDIR

    # choose frames
    indices = list(range(0, len(df), max(1, EVERY_N_FRAME)))[:MAX_FRAMES]
    df_sub = df.iloc[indices].reset_index(drop=True)

    # ---- Build trajectory poses FIRST (so Z0 is defined once) ----
    traj_pts = []
    Ts = []
    for _, row in df_sub.iterrows():
        T = pose_from_ext(row) @ T_EXT_TO_CAM
        Ts.append(T)
        traj_pts.append(T[:3, 3])
    traj_pts = np.asarray(traj_pts, dtype=float)

    # Choose Z reference for exaggeration
    if Z_REF is None:
        Z0 = float(traj_pts[0, 2])   # reference: first frame z
    else:
        Z0 = float(Z_REF)

    # Exaggerate trajectory Z (for visualization)
    traj_pts_ex = traj_pts.copy()
    traj_pts_ex[:, 2] = Z0 + (traj_pts_ex[:, 2] - Z0) * Z_EXAGGERATION

    # ---- Load first image for dims ----
    p0 = find_image_path(images_dir, df_sub.loc[0, "image_file"], USE_CIRCLE_SUFFIX)
    if p0 is None:
        raise FileNotFoundError("Could not find first image. Check IMAGES_SUBDIR and suffix.")
    img0 = cv2.imread(str(p0))
    if img0 is None:
        raise RuntimeError(f"Failed to read: {p0}")
    H, W = img0.shape[:2]

    # Define plane size: preserve aspect ratio
    plane_w = PLANE_WIDTH_M
    plane_h = plane_w * (H / W)

    all_pts = []
    all_cols = []

    for i in range(len(df_sub)):
        row = df_sub.iloc[i]
        img_path = find_image_path(images_dir, row["image_file"], USE_CIRCLE_SUFFIX)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # sample pixels
        vs = np.arange(0, H, PIXEL_STRIDE)
        us = np.arange(0, W, PIXEL_STRIDE)
        uu, vv = np.meshgrid(us, vs)
        uu = uu.reshape(-1)
        vv = vv.reshape(-1)

        # colors (BGR->RGB, normalize)
        cols = img[vv, uu, ::-1].astype(np.float32) / 255.0

        # points in camera frame (a plane in front of camera)
        x = (uu / float(W) - 0.5) * plane_w
        y = -(vv / float(H) - 0.5) * plane_h
        z = np.full_like(x, PLANE_DEPTH, dtype=np.float32)
        pts_cam = np.stack([x, y, z, np.ones_like(x)], axis=1)  # (N,4)

        # transform to world using precomputed pose
        T_world_cam = Ts[i]
        pts_w = (T_world_cam @ pts_cam.T).T[:, :3]

        # exaggerate Z for visualization
        pts_w[:, 2] = Z0 + (pts_w[:, 2] - Z0) * Z_EXAGGERATION

        all_pts.append(pts_w)
        all_cols.append(cols)

        if i % 10 == 0:
            print(f"Added frame {i}/{len(df_sub)}")

    if not all_pts:
        raise RuntimeError("No points created. Check image paths.")

    P = np.vstack(all_pts)
    C = np.vstack(all_cols)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(C.astype(np.float64))

    # Trajectory line (exaggerated)
    traj = o3d.geometry.LineSet()
    traj.points = o3d.utility.Vector3dVector(traj_pts_ex)
    lines = [[i, i + 1] for i in range(len(traj_pts_ex) - 1)]
    traj.lines = o3d.utility.Vector2iVector(lines)
    traj.colors = o3d.utility.Vector3dVector([[0.0, 1.0, 1.0] for _ in lines])

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    o3d.io.write_point_cloud(str(session / "frames_pointcloud.ply"), pcd)
    print("Saved point cloud:", session / "frames_pointcloud.ply")
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    main()