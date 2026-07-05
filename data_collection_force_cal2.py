import os
import time
import re
import serial
import cv2
import math

# =========================
# SETTINGS
# =========================
PORT = "COM6"
BAUD = 115200

INDENTOR_TYPE = "sphere1"
SAVE_DIR = r"./force_images3/set/sphere/"

CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720

STEP_N = 0.1
START_AT_N = 0.0              # Now we include 0.0
STABLE_DB_N = 0.02            # Tight sync tolerance
STABLE_TIME_S = 0.15          # Must stay stable this long
MIN_TIME_BETWEEN = 0.2        # Prevent rapid duplicate saves

USE_CURRENT = True

# =========================
# HELPERS
# =========================
num_re = re.compile(r"[-+]?\d*\.?\d+")

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def fname(indent: str, f: float) -> str:
    s = f"{f:.1f}".replace(".", "p")
    return f"{indent}_{s}n.jpg"

def flush_camera(cap, n=3):
    for _ in range(n):
        cap.grab()

ensure_dir(SAVE_DIR)

# =========================
# SERIAL
# =========================
ser = serial.Serial(PORT, BAUD, timeout=1)
ser.setDTR(True)
ser.setRTS(True)
time.sleep(0.2)

# Set gauge to Newtons and live mode
ser.write(b"N\r")
time.sleep(0.05)
ser.write(b"CUR\r")
time.sleep(0.05)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

if not cap.isOpened():
    raise RuntimeError(f"Camera not opened. Try CAM_INDEX=1 or 2.")

print("✅ Running with strict synchronization")
print("Saving to:", SAVE_DIR)
print("Press Ctrl+C to stop.\n")

# =========================
# SYNC STATE VARIABLES
# =========================
target_step = START_AT_N
stable_start = None
last_time = 0

try:
    while True:
        # --- Read force ---
        ser.write(b"?C\r" if USE_CURRENT else b"?\r")
        line = ser.readline()

        if not line:
            continue

        s = line.decode(errors="ignore").strip()
        m = num_re.search(s)
        if not m:
            continue

        force_n = float(m.group())
        now = time.time()

        print(f"Force={force_n:.3f} N | target={target_step:.1f} N")

        # --- Sequential synchronization logic ---
        if target_step >= START_AT_N:

            # Check if force is within sync window
            if abs(force_n - target_step) <= STABLE_DB_N:

                # Start stability timer if not already started
                if stable_start is None:
                    stable_start = now

                # If stable long enough and spacing respected
                if (now - stable_start) >= STABLE_TIME_S and (now - last_time) >= MIN_TIME_BETWEEN:

                    flush_camera(cap, n=3)

                    ret, frame = cap.read()
                    if not ret:
                        print("❌ Camera read failed")
                    else:
                        filename = fname(INDENTOR_TYPE, target_step)
                        path = os.path.join(SAVE_DIR, filename)

                        # Avoid overwrite
                        if os.path.exists(path):
                            base, ext = os.path.splitext(filename)
                            k = 2
                            while True:
                                alt = os.path.join(SAVE_DIR, f"{base}_v{k}{ext}")
                                if not os.path.exists(alt):
                                    path = alt
                                    break
                                k += 1

                        cv2.imwrite(path, frame)

                        print(f"✅ SAVED (synced): {os.path.basename(path)} | force={force_n:.3f}\n")

                        last_time = now
                        stable_start = None

                        # Move to next step
                        target_step = round(target_step + STEP_N, 10)

            else:
                # Not stable near target → reset timer
                stable_start = None

        time.sleep(0.02)

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    cap.release()
    ser.close()