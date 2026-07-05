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
MODEL_PATH = "hybrid_cnn_g2_model_hi_both_2n.h5"
G2_SCALER_PATH = "g2_scaler_hi_both_2n.pkl"
FORCE_SCALER_PATH = "force_scaler_hi_both_2n.pkl"
CIRCLE_JSON = "circle_data3.json"

PORT = "COM6"
BAUD = 115200
CAM_INDEX = 0

IMG_SIZE = 32
NUM_CYCLES = 5
SAVE_CSV = "hysteresis_results_hi_both_2n_new.csv"

FORCE_DEADBAND = 0.02
CYCLE_RESET_THRESHOLD = 0.0
CYCLE_HIGH_THRESHOLD = 0.1

# =========================
# LOAD MODEL (NO COMPILE)
# =========================
model = load_model(MODEL_PATH, compile=False)

# =========================
# LOAD SCALERS (CRITICAL)
# =========================
g2_scaler = joblib.load(G2_SCALER_PATH)
force_scaler = joblib.load(FORCE_SCALER_PATH)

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

def crop_circle_training_style(frame, cx, cy, r):
    h, w = frame.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, thickness=-1)

    # Convert to BGRA like training
    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask

    x0, y0, x1, y1 = circle_bbox(cx, cy, r)
    x0c, y0c, x1c, y1c = clamp_bbox(x0, y0, x1, y1, w, h)

    # IMPORTANT: +1 like training
    circ_crop = bgra[y0c:y1c+1, x0c:x1c+1]

    return circ_crop

# =========================
# G² COMPUTATION (TRAINING STYLE)
# =========================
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
def compute_g2(cropped, mask):
    I = cropped[:, :, 1]  # GREEN channel only
    grad_x = cv2.Sobel(I, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(I, cv2.CV_64F, 0, 1, ksize=3)
    G2 = grad_x**2 + grad_y**2
    vals = G2[mask > 0]
    return float(np.mean(vals)) if vals.size else 0.0

def compute_g2_training(cropped_bgr, mask_alpha):
    I = cropped_bgr[:, :, 1]  # GREEN channel only

    grad_x = cv2.Sobel(I, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(I, cv2.CV_64F, 0, 1, ksize=3)
    G2 = grad_x**2 + grad_y**2

    vals = G2[mask_alpha > 0]
    return float(np.mean(vals)) if vals.size else 0.0

# =========================
# SERIAL SETUP
# =========================
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(0.2)
num_re = re.compile(r"[-+]?\d*\.?\d+")

# =========================
# CAMERA SETUP
# =========================
CAM_INDEX = 0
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
last_force = 0

print("\n=== Real-Time Hybrid Hysteresis Test ===")
print("Start smooth loading/unloading cycles.")
print("Press Ctrl+C to stop.\n")
cx, cy, r = load_circle_data("circle_data3.json")
state = "WAITING_FOR_LOAD"
# =========================
# OFFSET COMPENSATION
# =========================
OFFSET_WINDOW = 10
initial_predictions = []
offset_value = 0.0
offset_ready = False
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
        mask_alpha = circ_crop[:, :, 3]

        # Force outside-circle pixels to zero
        cropped_bgr[mask_alpha == 0] = 0

        # For G2 computation use cropped_bgr
        mask = valid_mask_from_cropped(cropped_bgr)
        # mask_alpha = circ_crop[:, :, 3]

        # ---- COMPUTE G² ----
        g2_value = compute_g2_training(cropped_bgr, mask)

        # ---- PREPARE IMAGE FOR CNN ----
        gray_crop = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray_crop, (32, 32))

        img_input = resized / 255.0
        img_input = img_input.reshape(1, 32, 32, 1)

        # ---- SCALE G² ----
        g2_scaled = g2_scaler.transform([[g2_value]])

        # ---- HYBRID PREDICTION ----
        pred_scaled = model.predict([img_input, g2_scaled], verbose=0)[0][0]
        force_pred_raw = force_scaler.inverse_transform([[pred_scaled]])[0][0]

        # ---- OFFSET CALCULATION ----
        if not offset_ready:
            initial_predictions.append(force_pred_raw)

            if len(initial_predictions) >= OFFSET_WINDOW:
                offset_value = np.mean(initial_predictions)
                offset_ready = True
                print(f"✅ Offset calibrated: {offset_value:.4f} N")

            force_pred = force_pred_raw  # no subtraction yet
        else:
            force_pred = force_pred_raw - offset_value

        # Prevent negative after subtraction
        force_pred = max(force_pred, 0.0)

        # ---- PRINT DEBUG VALUES ----
        print(f"G2 raw: {g2_value:.3f} | G2 scaled: {g2_scaled[0][0]:.4f}")

        # ---- DRAW TEXT ON CROPPED IMAGE ----
        display_img = cropped_bgr.copy()

        cv2.putText(display_img, f"GT: {force_gt:.2f} N",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)

        cv2.putText(display_img, f"Pred: {force_pred:.2f} N",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)

        cv2.putText(display_img, f"G2: {g2_value:.1f}",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 0, 0), 2)

        # ---- SHOW CROPPED IMAGE ----
        cv2.imshow("Cropped Sensor View", display_img)

        if cv2.waitKey(1) & 0xFF == 27:
            break

       # -------- STATE MACHINE CYCLE LOGIC --------

        if state == "WAITING_FOR_LOAD":
            if force_gt > 0.3:
                state = "LOADING"

        elif state == "LOADING":
            if force_gt < last_force - FORCE_DEADBAND:
                state = "UNLOADING"

        elif state == "UNLOADING":
            if force_gt < 0.1:
                print(f"\n🔁 Completed Cycle {cycle}")
                cycle += 1
                state = "WAITING_FOR_LOAD"

        # Update direction for display
        if force_gt > last_force + FORCE_DEADBAND:
            direction = "LOADING"
        elif force_gt < last_force - FORCE_DEADBAND:
            direction = "UNLOADING"

        last_force = force_gt

        # ---- PRINT STATUS ----
        print(
            f"[Cycle {cycle:02d}] "
            f"{direction:<10} | "
            f"GT: {force_gt:6.3f} N | "
            f"Pred: {force_pred:6.3f} N | "
            f"G2: {g2_value:10.2f}"
        )

        # ---- STORE DATA ----
        records.append({
            "cycle": cycle,
            "direction": direction,
            "force_gt": force_gt,
            "force_pred": force_pred,
            "g2_value": g2_value,
            "timestamp": time.time()
        })

        time.sleep(0.03)

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    cap.release()
    ser.close()

# =========================
# SAVE CSV
# =========================
df = pd.DataFrame(records)
df.to_csv(SAVE_CSV, index=False)
print(f"\nSaved data to: {SAVE_CSV}")

# =========================
# HYSTERESIS PLOT
# =========================
plt.figure(figsize=(8,6))

for c in range(1, cycle):
    df_c = df[df["cycle"] == c]
    plt.plot(df_c["force_gt"], df_c["force_pred"], alpha=0.6)

plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Hybrid Model Hysteresis (Multiple Cycles)")
plt.grid(True)
plt.tight_layout()
plt.show()