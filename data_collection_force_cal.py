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

INDENTOR_TYPE = "cylinder2"
SAVE_DIR = r"./force_images2/cylinder/3mm/"  # change if needed

CAM_INDEX = 0           # try 0, then 1, then 2...
CAM_WIDTH = 1280
CAM_HEIGHT = 720

STEP_N = 0.1
START_AT_N = 0.1        # don't save at 0.0
DEADBAND_N = 0.03       # must be within this margin around the target step
MIN_TIME_BETWEEN = 0.2  # seconds

USE_CURRENT = True      # use ?C (current reading) for best sync

# =========================
# HELPERS
# =========================
num_re = re.compile(r"[-+]?\d*\.?\d+")

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def step_value(force_n: float) -> float:
    # round DOWN to nearest 0.1 step (floor)
    return math.floor(force_n / STEP_N) * STEP_N

def fname(indent: str, f: float) -> str:
    # 2.3 -> sphere_2p3n.jpg
    s = f"{f:.1f}".replace(".", "p")
    return f"{indent}_{s}n.jpg"

ensure_dir(SAVE_DIR)

# =========================
# SERIAL
# =========================
ser = serial.Serial(PORT, BAUD, timeout=1)
ser.setDTR(True)
ser.setRTS(True)
time.sleep(0.2)

# Put gauge in Newtons and live display mode (optional but good)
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
    raise RuntimeError(f"Camera not opened. Try CAM_INDEX=1 or 2. Current={CAM_INDEX}")

print("✅ Running")
print("Saving to:", SAVE_DIR)
print("Press Ctrl+C to stop.\n")

last_saved_step = None
last_time = 0

try:
    while True:
        # --- Read force ---
        ser.write(b"?C\r" if USE_CURRENT else b"?\r")
        line = ser.readline()

        if not line:
            print("No serial line (timeout).")
            continue

        s = line.decode(errors="ignore").strip()
        m = num_re.search(s)
        if not m:
            print("Could not parse:", repr(s))
            continue

        force_n = float(m.group())
        tgt = step_value(force_n)

        # --- DEBUG: show live force every loop ---
        print(f"Force={force_n:.3f} N | target_step={tgt:.1f} | raw={s}")


        # --- Capture rule: guarantee every 0.1 increment including 0.0 N ---
        now = time.time()

        # Initialize last_saved_step properly
        if last_saved_step is None:
            last_saved_step = -STEP_N  # so first valid step includes 0.0

        # Compute current step (floor)
        current_step = step_value(force_n)

        # If we've reached or passed a new step
        if current_step > last_saved_step:

            next_step = last_saved_step + STEP_N

            while next_step <= current_step:

                # Only save if force has truly reached this step
                if force_n >= next_step - DEADBAND_N:

                    if (now - last_time) >= MIN_TIME_BETWEEN:

                        ret, frame = cap.read()
                        if not ret:
                            print("❌ Camera read failed")
                            break

                        filename = fname(INDENTOR_TYPE, next_step)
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
                        print(f"✅ SAVED: {os.path.basename(path)}")

                        last_saved_step = next_step
                        last_time = now

                next_step += STEP_N

        time.sleep(0.02)

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    cap.release()
    ser.close()
