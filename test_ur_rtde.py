#!/usr/bin/env python3
"""
UR5 RTDE single-run trajectory execution script
==============================================
- First plan IK in PyBullet (DIRECT) and validate joint limits
- Then send the joint trajectory to a real UR robot via RTDE (single run, no loop)

Example:
  python controllers/testing/test_ur_rtde.py --robot-ip 192.168.1.20
"""

import argparse
import csv
import datetime as dt
import json
import os
import threading
import time
from typing import List, Tuple

import cv2
import numpy as np
import pybullet as p
import pybullet_data
from scipy.spatial.transform import Rotation as R

from retargeting.teleoperation.ur_rtde_node import UR5Node


URDF_PATH_DEFAULT = "/home/yuhao/13-DOF-Tactile-Gripper/retargeting/assets/urdf/ur5.urdf"
END_EFFECTOR_NAME = "tool0"
HOME_JOINT_RAD = [
    -2.652803529912262e-05,
    -0.6585565966418763,
    1.8193591276751917,
    -2.731877943078512,
    -1.5707200209247034,
    -3.1393495241748255,
]

TOOL_EXTENSION = 0.125
CIRCLE_RADIUS = 0.026
N_POINTS = 100
TRAJ_SPEED = 0.1

IK_MAX_ITER = 200
IK_TOLERANCE = 1e-5
JOINT6_TARGET = -np.pi
DATASET_ROOT_DEFAULT = "/home/yuhao/MVP/experiemnt_dataset"
RECORD_RATE_HZ_DEFAULT = 10.0
PYBULLET_BASE_Z = 0.5

INIT_LIFT_M = 0.006
POST_DROP_M = 0.01


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def angle_deg_between(v1: np.ndarray, v2: np.ndarray) -> float:
    a = normalize(v1)
    b = normalize(v2)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def rotation_from_z_axis(z_target: np.ndarray, up_hint: np.ndarray) -> R:
    z = normalize(z_target)
    if abs(np.dot(z, up_hint)) > 0.99:
        up_hint = np.array([1.0, 0.0, 0.0])
    x = normalize(np.cross(up_hint, z))
    y = np.cross(z, x)
    return R.from_matrix(np.column_stack([x, y, z]))


def get_link_index(robot_id: int, link_name: str) -> int:
    for i in range(p.getNumJoints(robot_id)):
        if p.getJointInfo(robot_id, i)[12].decode() == link_name:
            return i
    raise ValueError(f"Link '{link_name}' not found")


def get_movable_joints(robot_id: int) -> List[int]:
    return [i for i in range(p.getNumJoints(robot_id))
            if p.getJointInfo(robot_id, i)[2] != p.JOINT_FIXED]


def set_joints(robot_id: int, indices: List[int], angles: List[float]) -> None:
    for idx, ang in zip(indices, angles):
        p.resetJointState(robot_id, idx, float(ang))


def get_joint_limits(robot_id: int, joint_indices: List[int]) -> Tuple[List[float], List[float]]:
    lower_limits = []
    upper_limits = []
    for j in joint_indices:
        info = p.getJointInfo(robot_id, j)
        lower = float(info[8])
        upper = float(info[9])
        if lower < upper:
            lower_limits.append(lower)
            upper_limits.append(upper)
        else:
            lower_limits.append(-np.inf)
            upper_limits.append(np.inf)
    return lower_limits, upper_limits


def get_tool0_pose(robot_id: int, ee_link: int) -> Tuple[np.ndarray, np.ndarray]:
    state = p.getLinkState(robot_id, ee_link, computeForwardKinematics=True)
    pos = np.array(state[4])
    quat = np.array(state[5])
    return pos, quat


def virtual_ee_from_tool0(tool0_pos: np.ndarray, tool0_quat: np.ndarray,
                           extension: float) -> np.ndarray:
    rot = R.from_quat(tool0_quat)
    z_axis = rot.as_matrix()[:, 2]
    return tool0_pos + z_axis * extension


def solve_ik_for_virtual_ee(
    robot_id: int,
    ee_link: int,
    vee_target_pos: np.ndarray,
    vee_target_quat: np.ndarray,
    extension: float,
    ur5_joints: List[int],
    rest_poses: List[float],
    lower_limits: List[float],
    upper_limits: List[float],
) -> List[float]:
    rot = R.from_quat(vee_target_quat)
    z_axis = rot.as_matrix()[:, 2]
    tool0_target = vee_target_pos - z_axis * extension

    joint_ranges = [
        (u - l) if np.isfinite(l) and np.isfinite(u) else (2.0 * np.pi)
        for l, u in zip(lower_limits, upper_limits)
    ]

    joint_poses = p.calculateInverseKinematics(
        robot_id, ee_link,
        targetPosition=tool0_target.tolist(),
        targetOrientation=vee_target_quat.tolist(),
        lowerLimits=lower_limits,
        upperLimits=upper_limits,
        jointRanges=joint_ranges,
        restPoses=rest_poses,
        maxNumIterations=IK_MAX_ITER,
        residualThreshold=IK_TOLERANCE,
    )

    joint_angles = list(joint_poses[: len(ur5_joints)])
    clipped = []
    for a, lo, hi in zip(joint_angles, lower_limits, upper_limits):
        if np.isfinite(lo) and np.isfinite(hi):
            clipped.append(float(np.clip(a, lo, hi)))
        else:
            clipped.append(float(a))
    return clipped


def build_waypoints(
    circle_center: np.ndarray,
    tool0_x_init: np.ndarray,
    tool0_y_init: np.ndarray,
    circle_radius: float,
    n_points: int,
    z_lookat_circle_radius: float,
    z_lookat_circle_below_distance: float = 0.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    lookat_center = circle_center + np.array(
        [0.0, 0.0, -float(z_lookat_circle_below_distance)], dtype=float)
    waypoints = []
    for a in angles:
        vee_pos = circle_center + circle_radius * (
            np.cos(a) * tool0_x_init + np.sin(a) * tool0_y_init
        )
        lookat_pt = lookat_center + z_lookat_circle_radius * (
            np.cos(a) * tool0_x_init + np.sin(a) * tool0_y_init
        )
        z_dir = normalize(lookat_pt - vee_pos)
        tangent = normalize(-np.sin(a) * tool0_x_init + np.cos(a) * tool0_y_init)
        rot = rotation_from_z_axis(z_dir, up_hint=tangent)
        waypoints.append((vee_pos, rot.as_quat()))
    return waypoints


def plan_joint_trajectory(
    robot: int,
    ee_link: int,
    ur5_joints: List[int],
    waypoints: List[Tuple[np.ndarray, np.ndarray]],
    tool_extension: float,
    rest_poses: List[float],
    lower_limits: List[float],
    upper_limits: List[float],
    fixed_joint6: float = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    trajectory = []
    pos_errs_mm = []

    for i, (vee_target, vee_quat) in enumerate(waypoints):
        q = solve_ik_for_virtual_ee(
            robot, ee_link, vee_target, vee_quat, tool_extension,
            ur5_joints, rest_poses, lower_limits, upper_limits,
        )

        if fixed_joint6 is not None:
            q[5] = float(fixed_joint6)

        set_joints(robot, ur5_joints, q)
        p.stepSimulation()

        tool0_pos, tool0_quat = get_tool0_pose(robot, ee_link)
        actual_vee = virtual_ee_from_tool0(tool0_pos, tool0_quat, tool_extension)
        pos_err_mm = np.linalg.norm(actual_vee - vee_target) * 1000.0
        pos_errs_mm.append(pos_err_mm)

        q_np = np.array(q, dtype=float)
        trajectory.append(q_np)
        rest_poses = q

        if i % 10 == 0:
            print(f"  [Plan {i + 1:3d}/{len(waypoints)}] vee_err={pos_err_mm:.3f} mm")

    return trajectory, np.array(pos_errs_mm)


def replan_pass_from_current_q(
    urdf_path: str,
    start_q: np.ndarray,
    waypoints: List[Tuple[np.ndarray, np.ndarray]],
    tool_extension: float,
    fixed_joint6: float = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf")
        robot = p.loadURDF(urdf_path, basePosition=[0, 0, PYBULLET_BASE_Z], useFixedBase=True)

        ee_link = get_link_index(robot, END_EFFECTOR_NAME)
        all_movable = get_movable_joints(robot)
        ur5_joints = all_movable[:6]
        lower_limits, upper_limits = get_joint_limits(robot, ur5_joints)

        set_joints(robot, ur5_joints, start_q.tolist())
        p.stepSimulation()

        trajectory, errors_mm = plan_joint_trajectory(
            robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
            waypoints=waypoints, tool_extension=tool_extension,
            rest_poses=start_q.tolist(), lower_limits=lower_limits,
            upper_limits=upper_limits, fixed_joint6=fixed_joint6,
        )
        if not check_trajectory_limits(trajectory, lower_limits, upper_limits):
            raise RuntimeError("Runtime replanning produced out-of-limit points")
        return trajectory, errors_mm
    finally:
        if p.isConnected(cid):
            p.disconnect(cid)


def wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def align_trajectory_joint6_start_and_close_loop(
    waypoints: List[Tuple[np.ndarray, np.ndarray]],
    trajectory: List[np.ndarray],
    errors_mm: np.ndarray,
    joint6_target: float = JOINT6_TARGET,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[np.ndarray], np.ndarray]:
    if len(trajectory) == 0:
        return waypoints, trajectory, errors_mm

    joint6_err = [abs(wrap_to_pi(float(q[5]) - joint6_target)) for q in trajectory]
    best_idx = int(np.argmin(joint6_err))

    waypoints_aligned = waypoints[best_idx:] + waypoints[:best_idx]
    trajectory_aligned = trajectory[best_idx:] + trajectory[:best_idx]
    errors_aligned = np.roll(errors_mm, -best_idx)

    first_q = trajectory_aligned[0].copy()
    first_q[5] = joint6_target
    trajectory_aligned[0] = first_q

    for i in range(1, len(trajectory_aligned)):
        q_prev = float(trajectory_aligned[i - 1][5])
        q_raw = float(trajectory_aligned[i][5])
        q_cont = q_prev + wrap_to_pi(q_raw - q_prev)
        trajectory_aligned[i] = trajectory_aligned[i].copy()
        trajectory_aligned[i][5] = q_cont

    waypoints_aligned.append(waypoints_aligned[0])
    close_q = first_q.copy()
    prev_q5 = float(trajectory_aligned[-1][5])
    candidates = [joint6_target + k * 2 * np.pi for k in range(-2, 3)]
    close_q[5] = min(candidates, key=lambda x: abs(x - prev_q5))
    trajectory_aligned.append(close_q)
    errors_aligned = np.append(errors_aligned, errors_aligned[0])

    return waypoints_aligned, trajectory_aligned, errors_aligned


def shift_waypoints_world_z(
    waypoints: List[Tuple[np.ndarray, np.ndarray]],
    dz: float,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    offset = np.array([0.0, 0.0, float(dz)], dtype=float)
    return [(np.array(pos, dtype=float) + offset, np.array(quat, dtype=float))
            for pos, quat in waypoints]


def reverse_closed_waypoints(
    waypoints_closed: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if len(waypoints_closed) <= 1:
        return waypoints_closed
    unique = waypoints_closed[:-1]
    rev_unique = [unique[0]] + list(reversed(unique[1:]))
    return rev_unique + [unique[0]]


def compute_extended_ee_pose(tcp_pose: np.ndarray, tool_extension: float) -> np.ndarray:
    pos = tcp_pose[:3]
    rotvec = tcp_pose[3:]
    rot = R.from_rotvec(rotvec)
    z_axis = rot.as_matrix()[:, 2]
    extended_pos = pos + z_axis * tool_extension
    return np.concatenate([extended_pos, rotvec])


def wait_until_motion_stops(
    rtde: UR5Node,
    timeout_s: float = 20.0,
    stable_s: float = 0.3,
    poll_dt: float = 0.01,
) -> bool:
    t0 = time.monotonic()
    stable_start = None
    while time.monotonic() - t0 < timeout_s:
        moving = rtde.is_robot_moving()
        if moving:
            stable_start = None
        else:
            if stable_start is None:
                stable_start = time.monotonic()
            elif time.monotonic() - stable_start >= stable_s:
                return True
        time.sleep(poll_dt)
    return False


class DatasetRecorder:
    def __init__(
        self,
        rtde: UR5Node,
        tool_extension: float,
        dataset_root: str,
        camera_index: str,
        rate_hz: float,
    ) -> None:
        self.rtde = rtde
        self.tool_extension = float(tool_extension)
        self.dataset_root = dataset_root
        self.camera_index = str(camera_index)
        self.period = 1.0 / float(rate_hz)

        self._running = threading.Event()
        self._thread = None
        self._cap = None
        self._csv_file = None
        self._csv_writer = None
        self._images_dir = ""
        self._session_dir = ""
        self._start_monotonic = 0.0
        self._frame_idx = 0

    @property
    def session_dir(self) -> str:
        return self._session_dir

    def open_camera(self) -> None:
        """Open camera and start frame-drop thread (warmup stage, no recording)."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open USB camera (index={self.camera_index})")
        self._warmup_running = threading.Event()
        self._warmup_running.set()
        self._warmup_thread = threading.Thread(target=self._run_warmup, daemon=True)
        self._warmup_thread.start()

    def _run_warmup(self) -> None:
        """Continuously read and drop frames during warmup to stabilize auto exposure."""
        while self._warmup_running.is_set():
            self._cap.read()
            time.sleep(0.03)

    def start(self) -> None:
        """Stop warmup dropping, create session dir/CSV, and start recording."""
        # Stop warmup frame-drop thread
        if hasattr(self, "_warmup_running"):
            self._warmup_running.clear()
            self._warmup_thread.join(timeout=1.0)

        # If open_camera() was not called, open camera here
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open USB camera (index={self.camera_index})")

        os.makedirs(self.dataset_root, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_dir = os.path.join(self.dataset_root, ts)
        self._images_dir = os.path.join(self._session_dir, "images")
        os.makedirs(self._images_dir, exist_ok=True)

        csv_path = os.path.join(self._session_dir, "records.csv")
        self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "sample_idx", "timestamp_iso", "elapsed_s", "image_file",
            "q0", "q1", "q2", "q3", "q4", "q5",
            "tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz",
            "ext_ee_x", "ext_ee_y", "ext_ee_z", "ext_ee_rx", "ext_ee_ry", "ext_ee_rz",
        ])

        meta = {
            "created_at": dt.datetime.now().isoformat(timespec="milliseconds"),
            "dataset_root": self.dataset_root,
            "camera_index": self.camera_index,
            "record_rate_hz": 1.0 / self.period,
            "tool_extension": self.tool_extension,
        }
        with open(os.path.join(self._session_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=True, indent=2)

        self._start_monotonic = time.monotonic()
        self._running.set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        # Stop warmup if still running
        if hasattr(self, "_warmup_running"):
            self._warmup_running.clear()
            if hasattr(self, "_warmup_thread"):
                self._warmup_thread.join(timeout=1.0)
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def _run(self) -> None:
        next_t = time.monotonic()
        while self._running.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(next_t - now, 0.005))
                continue
            next_t += self.period

            ret, frame = self._cap.read()
            image_name = ""
            if ret:
                image_name = f"frame_{self._frame_idx:06d}.jpg"
                cv2.imwrite(os.path.join(self._images_dir, image_name), frame)

            feedback = self.rtde.get_feedback()
            q = np.array(feedback["joint_positions"], dtype=float)
            tcp_pose = np.array(feedback["tcp_pose"], dtype=float)
            ext_ee_pose = compute_extended_ee_pose(tcp_pose, self.tool_extension)

            t_iso = dt.datetime.now().isoformat(timespec="milliseconds")
            elapsed_s = now - self._start_monotonic
            self._csv_writer.writerow([
                self._frame_idx, t_iso, f"{elapsed_s:.6f}", image_name,
                *[f"{v:.9f}" for v in q.tolist()],
                *[f"{v:.9f}" for v in tcp_pose.tolist()],
                *[f"{v:.9f}" for v in ext_ee_pose.tolist()],
            ])
            self._csv_file.flush()
            self._frame_idx += 1


def check_trajectory_limits(
    trajectory: List[np.ndarray],
    lower_limits: List[float],
    upper_limits: List[float],
    tol: float = 1e-8,
) -> bool:
    lower = np.array(lower_limits)
    upper = np.array(upper_limits)
    ok = True
    for i, q in enumerate(trajectory):
        if np.any(q < lower - tol) or np.any(q > upper + tol):
            print(f"[Error] Waypoint {i} exceeds joint limits: q={np.round(q, 6)}")
            ok = False
    return ok


def draw_axes(pos: np.ndarray, rot: R, length: float = 0.02, life: float = 0.0) -> None:
    mat = rot.as_matrix()
    for i, col in enumerate([[1, 0, 0], [0, 1, 0], [0, 0, 1]]):
        p.addUserDebugLine(
            pos.tolist(), (pos + mat[:, i] * length).tolist(),
            col, lineWidth=2, lifeTime=life,
        )


def draw_circle_permanent(
    center: np.ndarray, radius: float,
    ax: np.ndarray, ay: np.ndarray,
    n: int = 60, color=(0.2, 0.9, 0.2),
) -> None:
    angles = np.linspace(0, 2 * np.pi, n + 1)
    pts = [center + radius * (np.cos(a) * ax + np.sin(a) * ay) for a in angles]
    for i in range(n):
        p.addUserDebugLine(pts[i].tolist(), pts[i + 1].tolist(),
                           list(color), lineWidth=2, lifeTime=0)


def draw_cone_wireframe(apex: np.ndarray,
                        waypoints: List[Tuple[np.ndarray, np.ndarray]],
                        n_lines: int = 12) -> None:
    step = max(1, len(waypoints) // n_lines)
    for pt, _ in waypoints[::step]:
        p.addUserDebugLine(apex.tolist(), pt.tolist(),
                           [0.8, 0.4, 0.1], lineWidth=1, lifeTime=0)


def simulate_trajectory_gui(
    robot: int,
    ee_link: int,
    ur5_joints: List[int],
    waypoints: List[Tuple[np.ndarray, np.ndarray]],
    trajectory: List[np.ndarray],
    tool_extension: float,
    sim_traj_speed: float,
) -> np.ndarray:
    sim_errors_mm = []
    link_line_id = None
    print("[Sim] Starting single-run PyBullet GUI preview...")
    for i, ((vee_target, _), q) in enumerate(zip(waypoints, trajectory)):
        set_joints(robot, ur5_joints, q.tolist())
        p.stepSimulation()

        tool0_pos, tool0_quat = get_tool0_pose(robot, ee_link)
        actual_vee = virtual_ee_from_tool0(tool0_pos, tool0_quat, tool_extension)
        err_mm = np.linalg.norm(actual_vee - vee_target) * 1000.0
        sim_errors_mm.append(err_mm)

        if link_line_id is None:
            link_line_id = p.addUserDebugLine(
                tool0_pos.tolist(), actual_vee.tolist(),
                [1.0, 0.55, 0.0], lineWidth=5, lifeTime=0)
        else:
            link_line_id = p.addUserDebugLine(
                tool0_pos.tolist(), actual_vee.tolist(),
                [1.0, 0.55, 0.0], lineWidth=5, lifeTime=0,
                replaceItemUniqueId=link_line_id)
        draw_axes(actual_vee, R.from_quat(tool0_quat), length=0.018,
                  life=sim_traj_speed * 4)

        if i % 10 == 0:
            print(f"  [Sim {i + 1:3d}/{len(trajectory)}] vee_err={err_mm:.3f} mm")
        time.sleep(sim_traj_speed)

    sim_errors_mm = np.array(sim_errors_mm)
    print(
        f"[Sim] Preview completed, error (mm): mean={sim_errors_mm.mean():.4f}  "
        f"max={sim_errors_mm.max():.4f}  std={sim_errors_mm.std():.4f}"
    )
    return sim_errors_mm


# ── Core execution helper (with end-point settling wait) ─────────────────────
def exec_servo_pass(
    rtde: UR5Node,
    trajectory: List[np.ndarray],
    step_dt: float,
    label: str,
    turn_hold_steps: int,
    q_hold: np.ndarray,
    end_hold_steps: int = 10,
    end_hold_timeout: float = 3.0,
    end_hold_tol_deg: float = 0.5,
) -> None:
    """
    Execute one servoJ trajectory segment.

    Turn start: first hold q_hold (current real pose) for turn_hold_steps to avoid
    one-step motion in the previous direction due to internal servo buffering.

    Trajectory end: keep sending the final target until joint error < end_hold_tol_deg
    and hold count >= end_hold_steps, or until end_hold_timeout seconds.
    This ensures the robot truly reaches the endpoint and velocity is near zero
    before stop_servo_mode, avoiding a mid-motion pose being used by later moveL.
    """
    # 1) Hold at turning start using current real pose to avoid old-direction step
    for _ in range(turn_hold_steps):
        rtde.servo_to_joint_positions(q_hold, dt=step_dt)
        time.sleep(step_dt)

    # 2) Execute full main trajectory (start from point 0, do not skip)
    for i, q in enumerate(trajectory):
        ok = rtde.servo_to_joint_positions(q, dt=step_dt)
        if not ok:
            raise RuntimeError(f"servoJ send failed, {label} waypoint {i}")
        if i % 10 == 0:
            print(f"  [Exec {label} {i + 1:3d}/{len(trajectory)}] "
                  f"q={np.round(q, 4)}")
        time.sleep(step_dt)

    # 3) End settle wait: keep holding final point until reached
    q_end = trajectory[-1]
    tol_rad = np.deg2rad(end_hold_tol_deg)
    print(f"  [Exec {label}] Waiting to settle at end "
          f"(tol={end_hold_tol_deg}°, timeout={end_hold_timeout}s)...")
    t0 = time.monotonic()
    held = 0
    while True:
        rtde.servo_to_joint_positions(q_end, dt=step_dt)
        time.sleep(step_dt)
        held += 1

        fb = rtde.get_feedback()
        q_now = np.array(fb["joint_positions"], dtype=float)
        err_rad = float(np.max(np.abs(q_now - q_end)))

        if held % 5 == 0:
            print(f"  [Exec {label}] hold {held:3d} steps, "
                  f"end error={np.rad2deg(err_rad):.3f}°")

        # Condition: error within threshold and held enough steps
        if err_rad < tol_rad and held >= end_hold_steps:
            print(f"  [Exec {label}] ✓ Settled, "
                  f"error={np.rad2deg(err_rad):.3f}°, hold={held} steps")
            break

        # Timeout protection
        if time.monotonic() - t0 > end_hold_timeout:
            print(f"  [Exec {label}] WARNING: hold timeout {end_hold_timeout}s, "
                  f"forcing continue, current error={np.rad2deg(err_rad):.3f}°")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="UR5 RTDE single-run cone trajectory")
    parser.add_argument("--robot-ip", type=str, default=None)
    parser.add_argument("--urdf-path", type=str, default=URDF_PATH_DEFAULT)
    parser.add_argument("--tool-extension", type=float, default=TOOL_EXTENSION)
    parser.add_argument("--circle-radius", type=float, default=CIRCLE_RADIUS)
    parser.add_argument("--z-lookat-circle-radius", type=float, default=0.06)
    parser.add_argument("--z-lookat-circle-below-distance", type=float, default=0.05)
    parser.add_argument("--n-points", type=int, default=N_POINTS)
    parser.add_argument("--rtde-freq", type=int, default=100)
    parser.add_argument("--rtde-lookahead", type=float, default=0.1)
    parser.add_argument("--rtde-gain", type=int, default=300)
    parser.add_argument("--current-pose", action="store_true")
    parser.add_argument("--init-movej-velocity", type=float, default=2)
    parser.add_argument("--init-movej-acceleration", type=float, default=2)
    parser.add_argument("--init-lift-m", type=float, default=INIT_LIFT_M)
    parser.add_argument("--post-drop-m", type=float, default=POST_DROP_M)
    parser.add_argument("--movej-velocity", type=float, default=0.2)
    parser.add_argument("--movej-acceleration", type=float, default=0.2)
    parser.add_argument("--sim-traj-speed", type=float, default=TRAJ_SPEED)
    parser.add_argument("--traj-speed", type=float, default=TRAJ_SPEED)
    parser.add_argument("--turn-hold-steps", type=int, default=3,
                        help="Servo hold steps at current real pose during direction switch")
    parser.add_argument("--end-hold-steps", type=int, default=10,
                        help="Minimum hold steps required to confirm end-of-loop settling")
    parser.add_argument("--end-hold-timeout", type=float, default=3.0,
                        help="Maximum wait time (s) for end-of-loop settling")
    parser.add_argument("--end-hold-tol-deg", type=float, default=0.5,
                        help="Joint error threshold (deg) for end-of-loop settle check")
    parser.add_argument("--use-simulation", action="store_true")
    parser.add_argument("--camera-index", type=str, default="/dev/video5")
    parser.add_argument("--camera-warmup-s", type=float, default=5.0,
                        help="Camera warmup time (s) before trajectory start for auto-exposure")
    parser.add_argument("--record-rate-hz", type=float, default=RECORD_RATE_HZ_DEFAULT)
    parser.add_argument("--dataset-root", type=str, default=DATASET_ROOT_DEFAULT)
    parser.add_argument("--record-data", action="store_true")
    parser.add_argument("--fix-joint6", action="store_true")
    parser.add_argument("--fixed-joint6-rad", type=float, default=None)
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    if args.z_lookat_circle_radius <= args.circle_radius:
        parser.error("--z-lookat-circle-radius must be greater than --circle-radius")
    if args.z_lookat_circle_below_distance < 0:
        parser.error("--z-lookat-circle-below-distance must be non-negative")
    if args.post_drop_m < 0:
        parser.error("--post-drop-m must be non-negative")
    if args.turn_hold_steps < 0:
        parser.error("--turn-hold-steps must be non-negative")

    init_q = np.array(HOME_JOINT_RAD, dtype=float)

    def get_fixed_joint6(ref_q: np.ndarray):
        if args.fix_joint6:
            return (float(ref_q[5]) if args.fixed_joint6_rad is None
                    else float(args.fixed_joint6_rad))
        return None

    # ── Pure simulation branch ────────────────────────────────────────────────
    if args.use_simulation:
        if args.current_pose:
            print("[Sim] --current-pose is ignored in pure simulation mode; using HOME_JOINT_RAD.")
        if args.record_data:
            print("[Sim] --record-data is ignored in pure simulation mode.")

        start_q = init_q.copy()
        cid = p.connect(p.GUI)
        try:
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            robot = p.loadURDF(args.urdf_path,
                               basePosition=[0, 0, PYBULLET_BASE_Z], useFixedBase=True)
            p.resetDebugVisualizerCamera(
                cameraDistance=0.8, cameraYaw=50, cameraPitch=-25,
                cameraTargetPosition=[0.4, 0.0, 0.5])

            ee_link = get_link_index(robot, END_EFFECTOR_NAME)
            all_movable = get_movable_joints(robot)
            ur5_joints = all_movable[:6]
            lower_limits, upper_limits = get_joint_limits(robot, ur5_joints)

            set_joints(robot, ur5_joints, start_q.tolist())
            p.stepSimulation()

            tool0_pos_init, tool0_quat_init = get_tool0_pose(robot, ee_link)
            tool0_rot_init = R.from_quat(tool0_quat_init)
            tool0_mat_init = tool0_rot_init.as_matrix()
            tool0_z_init = tool0_mat_init[:, 2]
            tool0_x_init = tool0_mat_init[:, 0]
            tool0_y_init = tool0_mat_init[:, 1]
            vee_init = tool0_pos_init + tool0_z_init * args.tool_extension
            circle_center = vee_init
            apex_pos = tool0_pos_init

            p.addUserDebugText("tool0 (Apex)", apex_pos.tolist(),
                               textColorRGB=[1, 0.2, 0.2], textSize=1.2, lifeTime=0)
            p.addUserDebugText("Virtual EE (Circle Center)", circle_center.tolist(),
                               textColorRGB=[0.2, 1, 0.2], textSize=1.0, lifeTime=0)
            p.addUserDebugLine(apex_pos.tolist(), circle_center.tolist(),
                               [1.0, 0.55, 0.0], lineWidth=3, lifeTime=0)
            draw_axes(apex_pos, tool0_rot_init, length=0.04, life=0)
            draw_circle_permanent(circle_center, args.circle_radius,
                                  tool0_x_init, tool0_y_init, color=(0.2, 0.9, 0.2))
            lookat_center = circle_center + np.array(
                [0.0, 0.0, -float(args.z_lookat_circle_below_distance)], dtype=float)
            draw_circle_permanent(lookat_center, args.z_lookat_circle_radius,
                                  tool0_x_init, tool0_y_init, color=(0.9, 0.4, 0.2))

            waypoints = build_waypoints(
                circle_center=circle_center,
                tool0_x_init=tool0_x_init, tool0_y_init=tool0_y_init,
                circle_radius=args.circle_radius, n_points=args.n_points,
                z_lookat_circle_radius=args.z_lookat_circle_radius,
                z_lookat_circle_below_distance=args.z_lookat_circle_below_distance,
            )
            draw_cone_wireframe(apex_pos, waypoints)
            for vee_pos, _ in waypoints:
                p.addUserDebugPoints([vee_pos.tolist()], [[0.3, 0.6, 1.0]],
                                     pointSize=4, lifeTime=0)

            trajectory_fwd, errors_fwd = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints, tool_extension=args.tool_extension,
                rest_poses=start_q.tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            joint6_tgt = (float(start_q[5]) if args.fix_joint6 and args.fixed_joint6_rad is None
                          else (float(args.fixed_joint6_rad) if args.fix_joint6
                                else JOINT6_TARGET))
            waypoints_fwd, trajectory_fwd, errors_fwd = \
                align_trajectory_joint6_start_and_close_loop(
                    waypoints, trajectory_fwd, errors_fwd, joint6_tgt)

            waypoints_rev = reverse_closed_waypoints(
                shift_waypoints_world_z(waypoints_fwd, -args.post_drop_m))
            trajectory_rev, errors_rev = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_rev, tool_extension=args.tool_extension,
                rest_poses=trajectory_fwd[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            waypoints_fwd_2 = shift_waypoints_world_z(waypoints_fwd, -2.0 * args.post_drop_m)
            trajectory_fwd_2, errors_fwd_2 = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_fwd_2, tool_extension=args.tool_extension,
                rest_poses=trajectory_rev[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            waypoints_rev_2 = reverse_closed_waypoints(
                shift_waypoints_world_z(waypoints_fwd, -3.0 * args.post_drop_m))
            trajectory_rev_2, errors_rev_2 = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_rev_2, tool_extension=args.tool_extension,
                rest_poses=trajectory_fwd_2[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )

            limits_ok = all(
                check_trajectory_limits(t, lower_limits, upper_limits)
                for t in [trajectory_fwd, trajectory_rev,
                           trajectory_fwd_2, trajectory_rev_2]
            )
            if not limits_ok:
                raise RuntimeError("Planned trajectory contains out-of-limit points; execution aborted")

            all_errors = np.concatenate([errors_fwd, errors_rev,
                                         errors_fwd_2, errors_rev_2])
            print(f"[Plan Result] Error (mm): mean={all_errors.mean():.4f}  "
                  f"max={all_errors.max():.4f}  std={all_errors.std():.4f}")

            set_joints(robot, ur5_joints, trajectory_fwd[0].tolist())
            p.stepSimulation()
            input("[Ready] Press Enter to start simulation...")
            for wps, traj in [(waypoints_fwd, trajectory_fwd),
                              (waypoints_rev, trajectory_rev),
                              (waypoints_fwd_2, trajectory_fwd_2),
                              (waypoints_rev_2, trajectory_rev_2)]:
                simulate_trajectory_gui(
                    robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                    waypoints=wps, trajectory=traj,
                    tool_extension=args.tool_extension,
                    sim_traj_speed=args.sim_traj_speed,
                )
            print("[Sim] Pure simulation execution completed.")
        finally:
            if p.isConnected(cid):
                p.disconnect(cid)
        return

    # ── Real robot branch ─────────────────────────────────────────────────────
    if not args.robot_ip:
        parser.error("--robot-ip is required in real-robot mode")

    with UR5Node(
        robot_ip=args.robot_ip,
        frequency=args.rtde_freq,
        lookahead_time=args.rtde_lookahead,
        gain=args.rtde_gain,
    ) as rtde:
        feedback = rtde.get_feedback()
        current_q = np.array(feedback["joint_positions"], dtype=float)
        if current_q.shape[0] != 6:
            raise RuntimeError(f"Unexpected joint vector size: {current_q.shape}")

        print(f"[Info] Current joints (rad): {np.round(current_q, 4)}")
        print(f"[Info] Current TCP: {np.round(feedback['tcp_pose'], 4)}")

        if args.current_pose:
            start_q = current_q.copy()
            print("[Exec] Using current pose as start.")
        else:
            print("[Exec] moveJ → HOME_JOINT_RAD...")
            rtde.move_to_joint_positions(init_q,
                                         velocity=args.init_movej_velocity,
                                         acceleration=args.init_movej_acceleration,
                                         asynchronous=False)
            fb = rtde.get_feedback()
            start_q = np.array(fb["joint_positions"], dtype=float)
            print(f"[Info] Joints after HOME: {np.round(fb['joint_positions'], 4)}")
            if args.init_lift_m > 0:
                tcp_lift = np.array(fb["tcp_pose"], dtype=float)
                tcp_lift[2] += float(args.init_lift_m)
                print(f"[Exec] Lifting by {args.init_lift_m * 1000:.1f} mm...")
                rtde.rtde_c.moveL(tcp_lift.tolist(),
                                  args.movej_velocity, args.movej_acceleration)
                fb2 = rtde.get_feedback()
                start_q = np.array(fb2["joint_positions"], dtype=float)
                print(f"[Info] Joints after lift: {np.round(fb2['joint_positions'], 4)}")
            input("[Ready] Reached init position, press Enter to continue...")

        # ── PyBullet planning ─────────────────────────────────────────────────
        cid = p.connect(p.DIRECT)
        try:
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            robot = p.loadURDF(args.urdf_path,
                               basePosition=[0, 0, PYBULLET_BASE_Z], useFixedBase=True)

            ee_link = get_link_index(robot, END_EFFECTOR_NAME)
            all_movable = get_movable_joints(robot)
            ur5_joints = all_movable[:6]
            lower_limits, upper_limits = get_joint_limits(robot, ur5_joints)

            print(f"[Info] ee_link={ee_link}, ur5_joints={ur5_joints}")

            set_joints(robot, ur5_joints, start_q.tolist())
            p.stepSimulation()

            tool0_pos_init, tool0_quat_init = get_tool0_pose(robot, ee_link)
            tool0_rot_init = R.from_quat(tool0_quat_init)
            tool0_mat_init = tool0_rot_init.as_matrix()
            tool0_z_init = tool0_mat_init[:, 2]
            tool0_x_init = tool0_mat_init[:, 0]
            tool0_y_init = tool0_mat_init[:, 1]
            vee_init = tool0_pos_init + tool0_z_init * args.tool_extension
            circle_center = vee_init

            print(f"[Info] tool0={np.round(tool0_pos_init, 5)}, "
                  f"vee={np.round(vee_init, 5)}")

            waypoints = build_waypoints(
                circle_center=circle_center,
                tool0_x_init=tool0_x_init, tool0_y_init=tool0_y_init,
                circle_radius=args.circle_radius, n_points=args.n_points,
                z_lookat_circle_radius=args.z_lookat_circle_radius,
                z_lookat_circle_below_distance=args.z_lookat_circle_below_distance,
            )
            print(f"[Info] Total waypoints: {len(waypoints)}")

            trajectory_fwd, errors_fwd = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints, tool_extension=args.tool_extension,
                rest_poses=start_q.tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            joint6_tgt = (float(start_q[5]) if args.fix_joint6 and args.fixed_joint6_rad is None
                          else (float(args.fixed_joint6_rad) if args.fix_joint6
                                else JOINT6_TARGET))
            waypoints_fwd, trajectory_fwd, errors_fwd = \
                align_trajectory_joint6_start_and_close_loop(
                    waypoints, trajectory_fwd, errors_fwd, joint6_tgt)

            waypoints_rev = reverse_closed_waypoints(
                shift_waypoints_world_z(waypoints_fwd, -args.post_drop_m))
            trajectory_rev, errors_rev = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_rev, tool_extension=args.tool_extension,
                rest_poses=trajectory_fwd[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            waypoints_fwd_2 = shift_waypoints_world_z(waypoints_fwd, -2.0 * args.post_drop_m)
            trajectory_fwd_2, errors_fwd_2 = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_fwd_2, tool_extension=args.tool_extension,
                rest_poses=trajectory_rev[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )
            waypoints_rev_2 = reverse_closed_waypoints(
                shift_waypoints_world_z(waypoints_fwd, -3.0 * args.post_drop_m))
            trajectory_rev_2, errors_rev_2 = plan_joint_trajectory(
                robot=robot, ee_link=ee_link, ur5_joints=ur5_joints,
                waypoints=waypoints_rev_2, tool_extension=args.tool_extension,
                rest_poses=trajectory_fwd_2[-1].tolist(), lower_limits=lower_limits,
                upper_limits=upper_limits, fixed_joint6=get_fixed_joint6(start_q),
            )

            if args.fix_joint6:
                fv = (float(start_q[5]) if args.fixed_joint6_rad is None
                      else float(args.fixed_joint6_rad))
                print(f"[Debug] Fixed joint6={fv:.4f} rad ({np.rad2deg(fv):.3f}°)")

            limits_ok = all(
                check_trajectory_limits(t, lower_limits, upper_limits)
                for t in [trajectory_fwd, trajectory_rev,
                           trajectory_fwd_2, trajectory_rev_2]
            )
            if not limits_ok:
                raise RuntimeError("Planned trajectory contains out-of-limit points; execution aborted")

            all_errors = np.concatenate([errors_fwd, errors_rev,
                                         errors_fwd_2, errors_rev_2])
            print(f"\n{'=' * 50}")
            print(f"[Plan Result] Error (mm): mean={all_errors.mean():.4f}  "
                  f"max={all_errors.max():.4f}  std={all_errors.std():.4f}")
            print(f"[Plan] F->drop->R->drop->F2->drop->R2, "
                  f"drop each time by {args.post_drop_m * 1000:.1f} mm")

        finally:
            if p.isConnected(cid):
                p.disconnect(cid)

        # ── Real robot execution ──────────────────────────────────────────────
        recorder = None
        if args.record_data:
            recorder = DatasetRecorder(
                rtde=rtde, tool_extension=args.tool_extension,
                dataset_root=args.dataset_root,
                camera_index=args.camera_index, rate_hz=args.record_rate_hz,
            )

        try:
            print(f"\n[Exec] moveJ -> trajectory start: {np.round(trajectory_fwd[0], 4)}")
            rtde.move_to_joint_positions(
                trajectory_fwd[0],
                velocity=args.movej_velocity,
                acceleration=args.movej_acceleration,
                asynchronous=False,
            )
            input("[Ready] Reached trajectory start, press Enter to execute...")

            if recorder is not None:
                recorder.open_camera()
                print(f"[Record] Camera opened, warmup {args.camera_warmup_s:.0f}s (drop frames, no recording)...")
                for _s in range(int(args.camera_warmup_s), 0, -1):
                    print(f"  warmup {_s}s ...", end="\r", flush=True)
                    time.sleep(1.0)
                print()
                recorder.start()
                print(f"[Record] Warmup done, recording started: {recorder.session_dir}")

            rtde.start_servo_mode()
            step_dt = args.traj_speed
            try:
                # ── Pass 1: F ─────────────────────────────────────────────────
                # Already at exact start via moveJ; execute directly without turn hold
                for i, q in enumerate(trajectory_fwd):
                    ok = rtde.servo_to_joint_positions(q, dt=step_dt)
                    if not ok:
                        raise RuntimeError(f"servoJ failed, F waypoint {i}")
                    if i % 10 == 0:
                        print(f"  [Exec F {i + 1:3d}/{len(trajectory_fwd)}] "
                              f"q={np.round(q, 4)}")
                    time.sleep(step_dt)

                # End settle wait for F
                q_end_f = trajectory_fwd[-1]
                tol_rad = np.deg2rad(args.end_hold_tol_deg)
                print(f"  [Exec F] Waiting to settle at end...")
                t0 = time.monotonic()
                held = 0
                while True:
                    rtde.servo_to_joint_positions(q_end_f, dt=step_dt)
                    time.sleep(step_dt)
                    held += 1
                    fb = rtde.get_feedback()
                    q_now = np.array(fb["joint_positions"], dtype=float)
                    err = float(np.max(np.abs(q_now - q_end_f)))
                    if held % 5 == 0:
                        print(f"  [Exec F] hold {held:3d} steps, error={np.rad2deg(err):.3f}°")
                    if err < tol_rad and held >= args.end_hold_steps:
                        print(f"  [Exec F] ✓ Settled, error={np.rad2deg(err):.3f}°")
                        break
                    if time.monotonic() - t0 > args.end_hold_timeout:
                        print(f"  [Exec F] WARNING: timeout, current error={np.rad2deg(err):.3f}°")
                        break

                rtde.stop_servo_mode()
                # Extra wait after stop to ensure low-level controller is released and stable
                time.sleep(0.1)

                # drop 1
                if args.post_drop_m > 0:
                    fb_now = rtde.get_feedback()
                    tcp_now = np.array(fb_now["tcp_pose"], dtype=float)
                    tcp_now[2] -= float(args.post_drop_m)
                    print(f"[Exec] Drop after F by {args.post_drop_m * 1000:.1f} mm")
                    rtde.rtde_c.moveL(tcp_now.tolist(),
                                      args.movej_velocity, args.movej_acceleration)
                    # Wait for stability after moveL before reading next segment start
                    time.sleep(0.1)

                # ── Pass 2: R ─────────────────────────────────────────────────
                rtde.start_servo_mode()
                fb_turn = rtde.get_feedback()
                q_start_r = np.array(fb_turn["joint_positions"], dtype=float)
                print(f"[DebugTurn] ->R start q={np.round(q_start_r, 4)}")

                trajectory_rev_rt, _ = replan_pass_from_current_q(
                    urdf_path=args.urdf_path, start_q=q_start_r,
                    waypoints=waypoints_rev, tool_extension=args.tool_extension,
                    fixed_joint6=(
                        float(q_start_r[5]) if args.fix_joint6 and args.fixed_joint6_rad is None
                        else (float(args.fixed_joint6_rad) if args.fix_joint6 else None)
                    ),
                )
                exec_servo_pass(
                    rtde=rtde, trajectory=trajectory_rev_rt,
                    step_dt=step_dt, label="R",
                    turn_hold_steps=args.turn_hold_steps, q_hold=q_start_r,
                    end_hold_steps=args.end_hold_steps,
                    end_hold_timeout=args.end_hold_timeout,
                    end_hold_tol_deg=args.end_hold_tol_deg,
                )
                rtde.stop_servo_mode()
                time.sleep(0.1)

                # drop 2
                if args.post_drop_m > 0:
                    fb_now = rtde.get_feedback()
                    tcp_now = np.array(fb_now["tcp_pose"], dtype=float)
                    tcp_now[2] -= float(args.post_drop_m)
                    print(f"[Exec] Drop after R by {args.post_drop_m * 1000:.1f} mm")
                    rtde.rtde_c.moveL(tcp_now.tolist(),
                                      args.movej_velocity, args.movej_acceleration)
                    time.sleep(0.1)

                # ── Pass 3: F2 ────────────────────────────────────────────────
                rtde.start_servo_mode()
                fb_turn = rtde.get_feedback()
                q_start_f2 = np.array(fb_turn["joint_positions"], dtype=float)
                print(f"[DebugTurn] ->F2 start q={np.round(q_start_f2, 4)}")

                exec_servo_pass(
                    rtde=rtde, trajectory=trajectory_fwd_2,
                    step_dt=step_dt, label="F2",
                    turn_hold_steps=args.turn_hold_steps, q_hold=q_start_f2,
                    end_hold_steps=args.end_hold_steps,
                    end_hold_timeout=args.end_hold_timeout,
                    end_hold_tol_deg=args.end_hold_tol_deg,
                )
                rtde.stop_servo_mode()
                time.sleep(0.1)

                # drop 3
                if args.post_drop_m > 0:
                    fb_now = rtde.get_feedback()
                    tcp_now = np.array(fb_now["tcp_pose"], dtype=float)
                    tcp_now[2] -= float(args.post_drop_m)
                    print(f"[Exec] Drop after F2 by {args.post_drop_m * 1000:.1f} mm")
                    rtde.rtde_c.moveL(tcp_now.tolist(),
                                      args.movej_velocity, args.movej_acceleration)
                    time.sleep(0.1)

                # ── Pass 4: R2 ────────────────────────────────────────────────
                rtde.start_servo_mode()
                fb_turn = rtde.get_feedback()
                q_start_r2 = np.array(fb_turn["joint_positions"], dtype=float)
                print(f"[DebugTurn] ->R2 start q={np.round(q_start_r2, 4)}")

                trajectory_rev_2_rt, _ = replan_pass_from_current_q(
                    urdf_path=args.urdf_path, start_q=q_start_r2,
                    waypoints=waypoints_rev_2, tool_extension=args.tool_extension,
                    fixed_joint6=(
                        float(q_start_r2[5]) if args.fix_joint6 and args.fixed_joint6_rad is None
                        else (float(args.fixed_joint6_rad) if args.fix_joint6 else None)
                    ),
                )
                exec_servo_pass(
                    rtde=rtde, trajectory=trajectory_rev_2_rt,
                    step_dt=step_dt, label="R2",
                    turn_hold_steps=args.turn_hold_steps, q_hold=q_start_r2,
                    end_hold_steps=args.end_hold_steps,
                    end_hold_timeout=args.end_hold_timeout,
                    end_hold_tol_deg=args.end_hold_tol_deg,
                )

            finally:
                rtde.stop_servo_mode()

        finally:
            if recorder is not None:
                stopped = wait_until_motion_stops(rtde, timeout_s=10.0, stable_s=0.3)
                if not stopped:
                    print("[Record][Warn] Did not confirm full stop before timeout; forcing stop.")
                recorder.stop()
                print(f"[Record] Recording stopped: {recorder.session_dir}")

        fb_final = rtde.get_feedback()
        q_final = np.array(fb_final["joint_positions"], dtype=float)
        print(f"[Done] Final joints (rad): {np.round(q_final, 4)}")
        print(f"[Done] Final joints wrapped: "
              f"{np.round([wrap_to_pi(v) for v in q_final], 4)}")
        print("[Done] Real robot trajectory execution completed.")


if __name__ == "__main__":
    main()
