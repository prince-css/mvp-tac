"""
realtime_infer_fixed.py

Fixes applied vs original:
  1. Force-gated buffering: frames only enter the clip buffer once contact
     force >= CONTACT_THRESHOLD, preventing pre-contact frames from anchoring
     the EMA to class 0.
  2. EMA reset on loss of contact: if force drops back below threshold,
     the buffer and EMA are cleared so the next press starts fresh.
  3. Throttled CNC Z updates: goto_z is only called when the target Z
     changes by > Z_SEND_TOL mm, eliminating the 0.4 s serial block per
     frame that was starving the capture loop to ~2.5 fps.
  4. CNC Z updates moved to a background thread so serial I/O never
     stalls the camera / inference loop.
  5. STRIDE guard: inference only runs when the buffer contains exactly
     CLIP_LEN frames (was already the case, kept for clarity).
  6. Removed warmup timer -- gating on force is cleaner and sufficient.

Everything else (model arch, transforms, circle crop, EMA formula) is
intentionally identical to training so the preprocessing matches.
"""

import time
import re
import cv2
import serial
import numpy as np
import threading
from collections import deque

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import os
from datetime import datetime
# ============================================================
# CONFIG  (keep in sync with your training config)
# ============================================================
TRIALS_DIR = "./trials"
SAVE_FPS = 30            # output video fps (you can also read from camera)
VIDEO_CODEC = "mp4v"     # "mp4v" (mp4) is usually easiest on Windows
SWITCH_MARGIN = 0.07     # how much better new class must be (0.05–0.12 typical)
SWITCH_PATIENCE = 2      # number of consecutive updates required (1–3 typical)
MIN_CONF_TO_SWITCH = 0.35  # don't switch if new top is too uncertain
# ---- Model ----
CKPT_PATH       = "best_resnet_gru_sub.pt"
CLIP_LEN        = 16
IMG_SIZE        = 160
NUM_CLASSES     = 5
GRU_HIDDEN      = 256

CLASS_ID_TO_NAME = {0: "A20", 1: "A30", 2: "A40", 3: "A50", 4: "A60"}

# ---- Inference behaviour ----
STRIDE          = 4        # run model every N frames (when buffer full)
EMA_ALPHA       = 0.5      # higher = faster response (was 0.35 — too sluggish)

# Force gate: only buffer frames & show predictions when in contact
CONTACT_THRESHOLD = 0.05    # N  — tune to just above your noise floor

# ---- Camera ----
CAM_INDEX  = 0
CAM_WIDTH  = 1280
CAM_HEIGHT = 720

# ---- Circle ROI (must match training crop) ----
CIRCLE_ROI = {
    "ref_width":  1280,
    "ref_height": 720,
    "center_x":   677.6735409624666,
    "center_y":   386.4593794572206,
    "radius":     311.7597150796627,
    "auto_scale": True,
}

# ---- CNC (Z-only) ----
CNC_PORT       = "COM8"
CNC_BAUD       = 115200
FEED_Z         = 50

Z_NULL         = 0.0
Z_START        = -9.5
Z_MAX_PRESS    = -16.0
PRESS_DURATION = 60.0      # seconds for full travel
RETRACT_Z      = Z_START

Z_SEND_TOL     = 0.1     # mm — only send new Z when target changed by this much

# ---- Force gauge ----
FORCE_PORT      = "COM6"
FORCE_BAUD      = 115200
FORCE_THRESHOLD = 3     # N — stop pressing

# ---- UI ----
WINDOW_NAME        = "Palpation Real-time Hardness Classification"
SHOW_CROP_PREVIEW  = False

# ============================================================
# FORCE READER  (background thread, unchanged from original)
# ============================================================

class ForceReader:
    def __init__(self):
        self.ser = serial.Serial(
            FORCE_PORT, FORCE_BAUD,
            bytesize=8, parity="N", stopbits=1,
            timeout=1, rtscts=False, dsrdtr=False,
        )
        self.ser.setDTR(True)
        self.ser.setRTS(True)
        time.sleep(0.2)

        self.force   = 0.0
        self.running = True
        self._re     = re.compile(r"[-+]?\d*\.?\d+")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                self.ser.write(b"?\r")
                line = self.ser.readline()
                if line:
                    s = line.decode(errors="ignore").strip()
                    m = self._re.search(s)
                    if m:
                        self.force = float(m.group())
                time.sleep(0.05)
            except Exception as e:
                print("Force read error:", e)

    def get_force(self):
        return self.force

    def stop(self):
        self.running = False
        try:
            self.ser.close()
        except Exception:
            pass


# ============================================================
# CNC  — Z commands run in a background thread (FIX #3 & #4)
# ============================================================

class CNC:
    def __init__(self):
        self.ser        = serial.Serial(CNC_PORT, CNC_BAUD, timeout=1)
        self._lock      = threading.Lock()
        self._target_z  = None
        self._last_z    = None
        self._running   = True
        time.sleep(2)
        threading.Thread(target=self._z_loop, daemon=True).start()

    # ---- called from main loop (non-blocking) ----
    def set_target_z(self, z: float):
        with self._lock:
            self._target_z = round(z, 3)

    # ---- background thread: only writes when target has changed ----
    def _z_loop(self):
        while self._running:
            with self._lock:
                target = self._target_z
                last   = self._last_z

            if target is not None:
                if last is None or abs(target - last) >= Z_SEND_TOL:
                    self._send_raw(f"G90")
                    self._send_raw(f"G0 Z{target:.3f} F{FEED_Z}")
                    with self._lock:
                        self._last_z = target

            time.sleep(0.05)   # 20 Hz check — fast enough for smooth motion

    def _send_raw(self, cmd: str):
        try:
            self.ser.write((cmd + "\n").encode())
            time.sleep(0.05)   # minimal flush delay (was 0.2 s per send)
        except Exception as e:
            print("CNC send error:", e)

    def close(self):
        self._running = False
        try:
            self.ser.close()
        except Exception:
            pass


# ============================================================
# MODEL  (identical to training)
# ============================================================

class ResNetGRU(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=GRU_HIDDEN):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base.children())[:-1])   # [B,512,1,1]
        self.gru  = nn.GRU(input_size=512, hidden_size=hidden,
                           num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden),
                                  nn.Linear(hidden, num_classes))

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        f = self.encoder(x).flatten(1)    # [B*T, 512]
        f = f.reshape(B, T, -1)           # [B, T, 512]
        out, _ = self.gru(f)
        return self.head(out[:, -1, :])   # [B, num_classes]


def load_model(ckpt_path: str, device: torch.device) -> ResNetGRU:
    model = ResNetGRU().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ============================================================
# PREPROCESSING  (identical to eval_tf in training)
# ============================================================

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def apply_circle_crop_bgr(frame_bgr: np.ndarray, roi: dict) -> np.ndarray:
    """Crop to circle ROI, mask outside to black. Returns square RGB uint8."""
    h, w = frame_bgr.shape[:2]
    cx, cy, r = roi["center_x"], roi["center_y"], roi["radius"]

    if roi.get("auto_scale", True):
        sx = w / float(roi["ref_width"])
        sy = h / float(roi["ref_height"])
        cx *= sx;  cy *= sy;  r *= 0.5 * (sx + sy)

    cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))

    left  = max(cx - r, 0);  top   = max(cy - r, 0)
    right = min(cx + r, w);  bot   = min(cy + r, h)
    crop  = frame_bgr[top:bot, left:right].copy()

    ch, cw = crop.shape[:2]
    side   = max(ch, cw)
    py, px = side - ch, side - cw
    if py or px:
        crop = np.pad(crop,
                      ((py // 2, py - py // 2),
                       (px // 2, px - px // 2),
                       (0, 0)),
                      mode="constant", constant_values=0)

    side = crop.shape[0]
    rr   = min(r, side // 2)
    c    = side // 2
    yy, xx = np.ogrid[:side, :side]
    mask   = (xx - c) ** 2 + (yy - c) ** 2 <= rr ** 2
    crop[~mask] = 0

    return crop[..., ::-1]   # BGR -> RGB


def preprocess_bgr(frame_bgr: np.ndarray):
    """Returns (tensor [3,H,W], rgb_crop uint8)."""
    rgb_circ = apply_circle_crop_bgr(frame_bgr, CIRCLE_ROI)
    tensor   = eval_tf(Image.fromarray(rgb_circ))
    return tensor, rgb_circ


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def infer_clip(model: ResNetGRU,
               frame_buf: deque,
               device: torch.device):
    clip   = torch.stack(list(frame_buf), dim=0).unsqueeze(0).to(device)  # [1,T,C,H,W]
    logits = model(clip)[0]
    probs  = torch.softmax(logits, dim=0).cpu().numpy()
    return probs


def ema_update(prev, new, alpha):
    return new.copy() if prev is None else (1 - alpha) * prev + alpha * new


# ============================================================
# ZERO FORCE
# ============================================================

def auto_zero(force_reader: ForceReader, duration: float = 1.5) -> float:
    print("Zeroing force gauge...")
    vals, t0 = [], time.time()
    while time.time() - t0 < duration:
        vals.append(force_reader.get_force())
        time.sleep(0.02)
    offset = float(np.mean(vals)) if vals else 0.0
    print(f"  Zero offset: {offset:.4f} N")
    return offset
def overlay_on_cropped_window(rgb_circ, force_n, z_current, pred_text, conf_val,
                              in_contact, buf_len, clip_len, contact_th=0.3):
    """
    rgb_circ: square RGB uint8 (circle crop, outside masked to black)
    returns: BGR uint8 ready for cv2.imshow
    """
    disp = rgb_circ[..., ::-1].copy()  # RGB->BGR

    status = "IN CONTACT" if in_contact else f"NO CONTACT (<{contact_th:.2f}N)"
    color_status = (0, 255, 0) if in_contact else (0, 165, 255)

    # Put overlay near top-left (usually black region outside circle)
    cv2.putText(disp, f"Force: {force_n:.2f} N", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(disp, f"Z: {z_current:.3f} mm", (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(disp, f"Pred: {pred_text}  Conf: {conf_val:.2f}", (15, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.putText(disp, status, (15, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_status, 2)

    # Buffer fill bar at bottom of cropped window
    bar_max_w = min(300, disp.shape[1] - 40)
    bar_w = int(bar_max_w * buf_len / max(clip_len, 1))
    bar_color = (0, 255, 0) if buf_len == clip_len else (0, 165, 255)

    y0 = disp.shape[0] - 25
    cv2.rectangle(disp, (15, y0), (15 + bar_max_w, y0 + 18), (60, 60, 60), -1)
    if bar_w > 0:
        cv2.rectangle(disp, (15, y0), (15 + bar_w, y0 + 18), bar_color, -1)
    cv2.putText(disp, f"Buffer {buf_len}/{clip_len}", (20 + bar_max_w, y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    return disp

# ============================================================
# MAIN
# ============================================================
import os
from datetime import datetime

def main():
    device = torch.device("cpu")
    print("Device:", device)

    model = load_model(CKPT_PATH, device)
    print("Model loaded:", CKPT_PATH)

    # ----------------------------
    # Video save config
    # ----------------------------
    TRIALS_DIR = "./trials"
    os.makedirs(TRIALS_DIR, exist_ok=True)

    # Try to use camera FPS; fallback to 30
    # (Some webcams return 0 for FPS)
    SAVE_FPS_FALLBACK = 30

    # mp4v works on Windows most of the time
    FOURCC = cv2.VideoWriter_fourcc(*"mp4v")

    writer = None
    out_path = None

    # ============================================================
    # 1) Open camera FIRST and show CROPPED view immediately
    # ============================================================
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cam_fps = cap.get(cv2.CAP_PROP_FPS)
    save_fps = int(cam_fps) if cam_fps and cam_fps > 1 else SAVE_FPS_FALLBACK

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    print("Warming up camera... (CROPPED view; press ESC to abort before CNC moves)")
    warm_start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        _, rgb_circ = preprocess_bgr(frame)

        # Warmup display (cropped only)
        disp = overlay_on_cropped_window(
            rgb_circ=rgb_circ,
            force_n=0.0,
            z_current=RETRACT_Z,
            pred_text="WARMUP",
            conf_val=0.0,
            in_contact=False,
            buf_len=0,
            clip_len=CLIP_LEN,
            contact_th=CONTACT_THRESHOLD
        )
        cv2.putText(disp, "Press ESC to abort before CNC motion", (15, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        # ✅ Initialize writer ONCE we know disp size
        if writer is None:
            h, w = disp.shape[:2]
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(TRIALS_DIR, f"trial_{run_id}.mp4")
            writer = cv2.VideoWriter(out_path, FOURCC, save_fps, (w, h))
            if not writer.isOpened():
                print("[WARN] VideoWriter failed to open. Video will NOT be saved.")
                writer = None
            else:
                print(f"Saving video to: {out_path}  (size={w}x{h}, fps={save_fps})")

        cv2.imshow(WINDOW_NAME, disp)

        # Write warmup frames too (optional). Comment out if you don't want warmup saved.
        if writer is not None:
            writer.write(disp)

        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            cv2.destroyAllWindows()
            if writer is not None:
                writer.release()
                print(f"✅ Video saved: {out_path}")
            print("Aborted before CNC initialization/motion.")
            return

        if time.time() - warm_start >= 1.0:
            break

    # ============================================================
    # 2) Initialize CNC + force AFTER camera is confirmed
    # ============================================================
    cnc = CNC()
    force_reader = ForceReader()

    cnc.set_target_z(RETRACT_Z)
    time.sleep(1.5)

    zero_offset = auto_zero(force_reader, duration=1.5)

    # ============================================================
    # 3) State
    # ============================================================
    frame_buf  = deque(maxlen=CLIP_LEN)
    step       = 0
    in_contact = False

    pred_text  = "----"
    conf_val   = 0.0
    z_current  = RETRACT_Z

    top2_text = ""

    press_start = time.time()
    print("Running. ESC to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            # ---- Force (zeroed, clamp to 0) ----
            force_n = max(force_reader.get_force() - zero_offset, 0.0)

            # ---- Z motion (non-blocking; CNC thread sends commands) ----
            elapsed = time.time() - press_start
            if elapsed <= PRESS_DURATION:
                progress  = elapsed / PRESS_DURATION
                z_current = Z_START + (Z_MAX_PRESS - Z_START) * progress
            else:
                z_current = Z_MAX_PRESS
            cnc.set_target_z(z_current)

            # ---- Preprocess (circle crop + eval_tf) ----
            tensor, rgb_circ = preprocess_bgr(frame)

            # ---- Force-gated buffering + reset on contact loss ----
            currently_in_contact = force_n >= CONTACT_THRESHOLD

            if currently_in_contact != in_contact:
                if not currently_in_contact:
                    frame_buf.clear()
                    pred_text = "----"
                    conf_val  = 0.0
                    top2_text = ""
                    step = 0
                    print("Contact lost — buffer reset.")
                else:
                    print("Contact made — starting buffering.")
                in_contact = currently_in_contact

            # ---- Update buffer + RAW inference ----
            if in_contact:
                frame_buf.append(tensor)
                step += 1

                if len(frame_buf) == CLIP_LEN and (step % STRIDE == 0):
                    probs_raw = infer_clip(model, frame_buf, device)

                    pred_id  = int(np.argmax(probs_raw))
                    conf_val = float(np.max(probs_raw))
                    pred_text = CLASS_ID_TO_NAME[pred_id]

                    top2 = np.argsort(-probs_raw)[:2]
                    id1, id2 = int(top2[0]), int(top2[1])
                    top2_text = f"{CLASS_ID_TO_NAME[id1]}:{probs_raw[id1]:.2f}  {CLASS_ID_TO_NAME[id2]}:{probs_raw[id2]:.2f}"

            # ---- Show ONLY cropped window with overlay ----
            disp = overlay_on_cropped_window(
                rgb_circ=rgb_circ,
                force_n=force_n,
                z_current=z_current,
                pred_text=pred_text,
                conf_val=conf_val,
                in_contact=in_contact,
                buf_len=len(frame_buf),
                clip_len=CLIP_LEN,
                contact_th=CONTACT_THRESHOLD
            )

            if top2_text:
                cv2.putText(disp, f"RAW top2: {top2_text}", (15, 175),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

            cv2.imshow(WINDOW_NAME, disp)

            # ✅ Write the same displayed frame to video
            if writer is not None:
                writer.write(disp)

            # ---- Stop conditions ----
            if force_n >= FORCE_THRESHOLD:
                print(f"Force {force_n:.2f} N >= threshold. Retracting.")
                break
            if cv2.waitKey(1) & 0xFF == 27:
                print("ESC pressed. Retracting.")
                break

    finally:
        # retract/stop motion
        cnc.set_target_z(Z_NULL)
        time.sleep(1.5)

        cap.release()
        cv2.destroyAllWindows()

        if writer is not None:
            writer.release()
            print(f"✅ Video saved: {out_path}")

        # force_reader.stop()  # keep commented if you prefer
        cnc.close()
        print("Done.")
if __name__ == "__main__":
    main()