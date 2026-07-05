import os
import time
import re
import json
import cv2
import serial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model

# =========================
# SETTINGS
# =========================
MODEL_PATH = "image_only_force_model_hi.h5"                  # <-- your image-only model
FORCE_SCALER_PATH = "force_scaler_hi.pkl"  # <-- same scaler used in training
CIRCLE_JSON = "circle_data3.json"

PORT = "COM6"
BAUD = 115200
CAM_INDEX = 0

IMG_SIZE = 32
NUM_CYCLES = 5
SAVE_CSV = "hysteresis_results_image_only.csv"

FORCE_DEADBAND = 0.02

# State machine thresholds (tune if needed)
LOAD_START_THRESHOLD = 0.3   # must exceed this to count as "loaded"
CYCLE_END_THRESHOLD  = 0.1   # considered "back to near-zero"

# =========================
# LOAD MODEL (NO COMPILE)
# =========================
model = load_model(MODEL_PATH, compile=False)

# =========================
# LOAD FORCE SCALER
# =========================
force_scaler = joblib.load(FORCE_SCALER_PATH)

# =========================
# CIRCLE CROP HELPERS (TRAINING STYLE)
# =========================
def load_circle_data(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "cx" in data and "cy" in data and "radius" in data:
        return int(data["cx"]), int(data["cy"]), int(data["radius"])

    if "circle" in data:
        c = data["circle"]
        return int(c["cx"]), int(c["cy"]), int(c["radius"])

    raise ValueError("Invalid circle_data.json format.")

def circle_bbox(cx, cy, r):
    return cx - r, cy - r, cx + r, cy + r

def clamp_bbox(x0, y0, x1, y1, w, h):
    x0c = max(0, x0)
    y0c = max(0, y0)
    x1c = min(w - 1, x1)
    y1c = min(h - 1, y1)
    return x0c, y0c, x1c, y1c

def crop_circle_training_style(frame_bgr, cx, cy, r):
    """Return BGRA crop exactly like your dataset script."""
    h, w = frame_bgr.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, thickness=-1)

    bgra = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask  # alpha

    x0, y0, x1, y1 = circle_bbox(cx, cy, r)
    x0c, y0c, x1c, y1c = clamp_bbox(x0, y0, x1, y1, w, h)

    return bgra[y0c:y1c+1, x0c:x1c+1]  # +1 matches training

# =========================
# SERIAL SETUP
# =========================
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(0.2)
num_re = re.compile(r"[-+]?\d*\.?\d+")

# =========================
# CAMERA SETUP
# =========================
CAM_WIDTH = 1280
CAM_HEIGHT = 720
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
if not cap.isOpened():
    raise RuntimeError("Camera not opened.")

# =========================
# DATA STORAGE
# =========================
records = []
cycle = 1
direction = "LOADING"
last_force = 0.0
state = "WAITING_FOR_LOAD"

cx, cy, r = load_circle_data(CIRCLE_JSON)

print("\n=== Real-Time IMAGE-ONLY Hysteresis Test ===")
print("Load/unload smoothly for multiple cycles.")
print("ESC to stop.\n")

try:
    while cycle <= NUM_CYCLES:

        # ---- READ GROUND TRUTH FORCE ----
        ser.write(b"?C\r")
        line = ser.readline()
        if not line:
            continue

        s = line.decode(errors="ignore").strip()
        m = num_re.search(s)
        if not m:
            continue

        force_gt = float(m.group())

        # ---- CAPTURE FRAME ----
        ret, frame = cap.read()
        if not ret:
            continue

        circ_crop = crop_circle_training_style(frame, cx, cy, r)
        if circ_crop.size == 0:
            print("⚠ Crop empty!")
            continue

        cropped_bgr = circ_crop[:, :, :3].copy()
        mask_alpha  = circ_crop[:, :, 3]

        # Force outside-circle pixels to zero (match your requirement)
        cropped_bgr[mask_alpha == 0] = 0

        # ---- PREPARE IMAGE FOR CNN (IMAGE-ONLY) ----
        gray_crop = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        img_input = (resized.astype(np.float32) / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 1)

        # ---- PREDICT (IMAGE ONLY) ----
        pred_scaled = float(model.predict(img_input, verbose=0)[0][0])
        force_pred = float(force_scaler.inverse_transform([[pred_scaled]])[0][0])-0.35  # <-- adjust if you see consistent bias

        # ---- SHOW CROPPED IMAGE + TEXT ----
        display_img = cropped_bgr.copy()

        cv2.putText(display_img, f"Cycle: {cycle}/{NUM_CYCLES}  State: {state}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(display_img, f"GT: {force_gt:.2f} N",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(display_img, f"Pred: {force_pred:.2f} N",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Cropped Sensor View (Image Only)", display_img)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

        # -------- Direction estimation (for logging) --------
        if force_gt > last_force + FORCE_DEADBAND:
            direction = "LOADING"
        elif force_gt < last_force - FORCE_DEADBAND:
            direction = "UNLOADING"
        # else keep previous direction

        # -------- State machine for cycle counting --------
        if state == "WAITING_FOR_LOAD":
            if force_gt >= LOAD_START_THRESHOLD:
                state = "LOADING"

        elif state == "LOADING":
            # Detect turning point: force starts decreasing
            if force_gt < last_force - FORCE_DEADBAND:
                state = "UNLOADING"

        elif state == "UNLOADING":
            # End of cycle when back near zero
            if force_gt <= CYCLE_END_THRESHOLD:
                print(f"\n🔁 Completed Cycle {cycle}")
                cycle += 1
                state = "WAITING_FOR_LOAD"

        last_force = force_gt

        # ---- PRINT STATUS ----
        print(
            f"[Cycle {cycle:02d}] {direction:<10} | "
            f"GT: {force_gt:6.3f} N | Pred: {force_pred:6.3f} N"
        )

        # ---- STORE DATA ----
        records.append({
            "cycle": cycle,
            "direction": direction,
            "force_gt": force_gt,
            "force_pred": force_pred,
            "timestamp": time.time()
        })

        time.sleep(0.03)

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    cap.release()
    ser.close()
    cv2.destroyAllWindows()

# =========================
# SAVE CSV
# =========================
out_df = pd.DataFrame(records)
out_df.to_csv(SAVE_CSV, index=False)
print(f"\nSaved data to: {SAVE_CSV}")

# =========================
# QUICK PLOT
# =========================
plt.figure(figsize=(8,6))
for c in sorted(out_df["cycle"].unique()):
    df_c = out_df[out_df["cycle"] == c]
    plt.plot(df_c["force_gt"], df_c["force_pred"], alpha=0.6)
plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Image-Only Model Hysteresis (Multiple Cycles)")
plt.grid(True)
plt.tight_layout()
plt.show()