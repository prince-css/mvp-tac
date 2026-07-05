import os
import cv2
import numpy as np
import pandas as pd
import open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# -----------------------------
# CONFIG (edit these)
# -----------------------------
SESSION_DIR = r"C:\Users\rakib\Downloads\cad_models\cad_models\material\g_square\vision_reconstruction\20260304_180001"
CSV_NAME = "records.csv"
IMAGES_SUBDIR = "images"  # where original frames live (or circle frames live)

# If your cropped images are named frame_000123_circle.png, set this True
USE_CIRCLE_SUFFIX = True

# Sampling: use every Nth row to make video smaller/faster
EVERY_N = 3

# Output video
OUT_VIDEO = "trajectory_playback.mp4"
OUT_FPS = 10  # playback fps (not necessarily capture fps)

# 3D render size (right panel)
RENDER_W, RENDER_H = 960, 720

# Camera frustum look (purely visualization)
FRUSTUM_SCALE = 0.05  # meters (bigger = larger frustum)
# Intrinsics only affect frustum shape; we can guess them from image size
FOCAL_FACTOR = 1.2  # fx = fy = FOCAL_FACTOR * max(w,h)

# If you later have hand-eye, set this to a 4x4 matrix; for now identity
T_EXT_TO_CAM = np.eye(4)

# -----------------------------
# Helpers
# -----------------------------
def pose_from_ext(row):
    """Build T_base_ext from ext_ee pose (rotvec)."""
    t = np.array([row.ext_ee_x, row.ext_ee_y, row.ext_ee_z], dtype=float)
    rot = R.from_rotvec([row.ext_ee_rx, row.ext_ee_ry, row.ext_ee_rz]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = t
    return T

def to_o3d_frustum_lineset(K, width, height, T_world_cam, scale=0.05):
    """
    Create a frustum LineSet in Open3D.
    Open3D expects extrinsic as world->camera, but we usually have world<-camera (T_world_cam).
    So extrinsic = inv(T_world_cam).
    """
    extrinsic = np.linalg.inv(T_world_cam)
    ls = o3d.geometry.LineSet.create_camera_visualization(
        view_width_px=width,
        view_height_px=height,
        intrinsic=K,
        extrinsic=extrinsic,
        scale=scale,
    )
    return ls

def find_image_path(images_dir: Path, fname_from_csv: str, use_circle_suffix: bool):
    """
    Tries to locate the image:
    - direct CSV name
    - base_circle.png
    - base.png
    - base.jpg
    """
    p = images_dir / fname_from_csv
    if p.exists():
        return p

    base = Path(fname_from_csv).stem  # frame_000123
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

def render_open3d(vis: o3d.visualization.Visualizer, width: int, height: int):
    """Render current Open3D scene to an RGB image (uint8)."""
    vis.poll_events()
    vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return img

# -----------------------------
# Main
# -----------------------------
def main():
    session = Path(SESSION_DIR)
    csv_path = session / CSV_NAME
    images_dir = session / IMAGES_SUBDIR

    df = pd.read_csv(csv_path)

    # Subsample rows for playback
    idxs = list(range(0, len(df), max(1, EVERY_N)))
    df_sub = df.iloc[idxs].reset_index(drop=True)

    # Load first image to get size
    first_img_path = find_image_path(images_dir, df_sub.loc[0, "image_file"], USE_CIRCLE_SUFFIX)
    if first_img_path is None:
        raise FileNotFoundError("Could not find first image. Check IMAGES_SUBDIR and naming.")
    first = cv2.imread(str(first_img_path))
    if first is None:
        raise RuntimeError(f"Failed to read image: {first_img_path}")
    H_img, W_img = first.shape[:2]

    # Build a guessed intrinsic matrix (only for drawing frustums)
    f = FOCAL_FACTOR * float(max(W_img, H_img))
    K = np.array([[f, 0, W_img / 2.0],
                  [0, f, H_img / 2.0],
                  [0, 0, 1.0]], dtype=float)

    # Build all camera positions for trajectory line
    Ts = []
    points = []
    for _, row in df_sub.iterrows():
        T_base_ext = pose_from_ext(row)
        T_world_cam = T_base_ext @ T_EXT_TO_CAM
        Ts.append(T_world_cam)
        points.append(T_world_cam[:3, 3])
    points = np.asarray(points)

    # Create Open3D scene
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=RENDER_W, height=RENDER_H, visible=True)  # set False if you want headless

    # Coordinate frame
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    vis.add_geometry(frame)

    # Trajectory polyline
    traj = o3d.geometry.LineSet()
    traj.points = o3d.utility.Vector3dVector(points)
    lines = [[i, i + 1] for i in range(len(points) - 1)]
    traj.lines = o3d.utility.Vector2iVector(lines)
    traj.colors = o3d.utility.Vector3dVector([[0.0, 0.8, 1.0] for _ in lines])
    vis.add_geometry(traj)

    # Current frustum (will be replaced each frame)
    frustum = to_o3d_frustum_lineset(K, W_img, H_img, Ts[0], scale=FRUSTUM_SCALE)
    frustum.paint_uniform_color([1.0, 0.3, 0.2])
    vis.add_geometry(frustum)

    # Set a decent viewpoint (fit bounds)
    ctr = vis.get_view_control()
    bbox = traj.get_axis_aligned_bounding_box()
    vis.reset_view_point(True)
    ctr.set_lookat(bbox.get_center())
    ctr.set_front([0.0, -1.0, 0.2])
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_zoom(0.8)

    # Video writer: left panel is original image, right panel is 3D render
    out_w = W_img + RENDER_W
    out_h = max(H_img, RENDER_H)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(session / OUT_VIDEO), fourcc, OUT_FPS, (out_w, out_h))

    print(f"[Info] Writing video to: {session / OUT_VIDEO}")
    print(f"[Info] Frames: {len(df_sub)}  (every_n={EVERY_N})")

    for i in range(len(df_sub)):
        row = df_sub.iloc[i]
        img_path = find_image_path(images_dir, row["image_file"], USE_CIRCLE_SUFFIX)
        if img_path is None:
            print(f"[Warn] Missing image for row {i}: {row['image_file']}")
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[Warn] Failed read: {img_path}")
            continue

        # Update frustum
        vis.remove_geometry(frustum, reset_bounding_box=False)
        frustum = to_o3d_frustum_lineset(K, W_img, H_img, Ts[i], scale=FRUSTUM_SCALE)
        frustum.paint_uniform_color([1.0, 0.3, 0.2])
        vis.add_geometry(frustum, reset_bounding_box=False)

        # Render 3D panel
        render = render_open3d(vis, RENDER_W, RENDER_H)  # RGB uint8

        # Prepare side-by-side canvas
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        # Left: image
        img_resized = img
        if img.shape[0] != out_h:
            img_resized = cv2.resize(img, (W_img, out_h), interpolation=cv2.INTER_AREA)
        canvas[:, :W_img] = img_resized

        # Right: 3D render
        render_bgr = cv2.cvtColor(render, cv2.COLOR_RGB2BGR)
        if render_bgr.shape[0] != out_h:
            render_bgr = cv2.resize(render_bgr, (RENDER_W, out_h), interpolation=cv2.INTER_AREA)
        canvas[:, W_img:] = render_bgr

        # Overlay text
        cv2.putText(canvas, f"idx={int(row['sample_idx'])}  t={row['elapsed_s']:.3f}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        vw.write(canvas)

        if i % 20 == 0:
            print(f"  wrote {i}/{len(df_sub)}")

    vw.release()
    vis.destroy_window()
    print("[Done] Video saved.")


if __name__ == "__main__":
    main()