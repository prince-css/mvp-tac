import os
import time
import cv2
import serial
import numpy as np
import pandas as pd
from datetime import datetime
import threading
import re

# ============================================================
# CONFIG
# ============================================================

# CNC (Z-only)
CNC_PORT = "COM8"
CNC_BAUD = 115200
FEED_Z = 50

Z_START = -9
Z_MAX_PRESS = -16.000   # max safe limit
PRESS_DURATION = 60.0   # seconds to slowly press
RETRACT_Z = Z_START

# Force gauge
FORCE_PORT = "COM6"
FORCE_BAUD = 115200
FORCE_THRESHOLD = 3.5  # stop at this force
FORCE_REGEX = re.compile(r"[-+]?\d*\.?\d+")

# Camera
CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
FPS = 30

# Output
OUT_DIR = "./auto_palpation_no_tumor_17trials"

# Trials
NUM_TRIALS = 17
REST_BETWEEN_TRIALS_SEC = 1.0

# ============================================================
# FORCE READER THREAD
# ============================================================

class ForceReader:
    def __init__(self):
        self.ser = serial.Serial(
            FORCE_PORT,
            FORCE_BAUD,
            bytesize=8,
            parity='N',
            stopbits=1,
            timeout=1,
            rtscts=False,
            dsrdtr=False
        )
        self.ser.setDTR(True)
        self.ser.setRTS(True)
        time.sleep(0.2)

        self.force = 0.0
        self.samples = []
        self.running = True
        self.num_re = re.compile(r"[-+]?\d*\.?\d+")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                self.ser.write(b"?\r")
                line = self.ser.readline()
                if line:
                    s = line.decode(errors="ignore").strip()
                    m = self.num_re.search(s)
                    if m:
                        f = float(m.group())
                        self.force = f
                        self.samples.append({"t": time.time(), "force_n": f})
                time.sleep(0.05)  # 20 Hz polling
            except Exception as e:
                print("Force read error:", e)

    def get_force(self):
        return self.force

    def stop(self):
        self.running = False
        try:
            self.ser.close()
        except:
            pass

# ============================================================
# CNC CONTROL (Z-only)
# ============================================================

class CNC:
    def __init__(self):
        self.ser = serial.Serial(CNC_PORT, CNC_BAUD, timeout=1)
        time.sleep(2)

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())
        time.sleep(0.2)

    def goto_z(self, z):
        self.send("G90")
        self.send(f"G0 Z{z:.3f} F{FEED_Z}")

    def close(self):
        try:
            self.ser.close()
        except:
            pass

def auto_zero(force_reader, duration=1.5):
    print("Zeroing force...")
    samples = []
    start = time.time()
    while time.time() - start < duration:
        samples.append(force_reader.get_force())
        time.sleep(0.02)
    offset = float(np.mean(samples)) if samples else 0.0
    print(f"Zero offset: {offset:.4f} N")
    return offset

# ============================================================
# MAIN AUTOMATION (17 Z-only palpations)
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    cnc = CNC()
    force_reader = ForceReader()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        cnc.close()
        force_reader.stop()
        raise RuntimeError("Camera not opened")

    # Start at retract position once
    cnc.goto_z(RETRACT_Z)
    time.sleep(1)

    for trial in range(1, NUM_TRIALS + 1):
        print(f"\n=== Trial {trial}/{NUM_TRIALS} (Z-only palpation) ===")

        # Ensure retracted before starting each trial
        cnc.goto_z(RETRACT_Z)
        time.sleep(REST_BETWEEN_TRIALS_SEC)

        zero_offset = auto_zero(force_reader, duration=1.5)

        # Create trial folder
        loc_dir = os.path.join(run_dir, f"loc_{trial:02d}")
        os.makedirs(loc_dir, exist_ok=True)
        force_path = os.path.join(loc_dir, "force.csv")

        # Reset force samples for this trial
        force_reader.samples = []

        start_time = time.time()
        z_current = Z_START
        cnc.goto_z(z_current)

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            raw_force = force_reader.get_force()
            current_force = max(raw_force - zero_offset, 0.0)
            elapsed = time.time() - start_time

            # Slow linear press over PRESS_DURATION
            if elapsed <= PRESS_DURATION:
                progress = elapsed / PRESS_DURATION
                z_current = Z_START + (Z_MAX_PRESS - Z_START) * progress
                cnc.goto_z(z_current)

            # Save frame
            frame_filename = os.path.join(loc_dir, f"frame_{frame_idx:04d}.jpg")
            cv2.putText(frame, f"Force: {current_force:.2f} N", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imwrite(frame_filename, frame)
            frame_idx += 1

            cv2.imshow("Auto Palpation (No Tumor, Z-only)", frame)

            # Stop when threshold reached
            if current_force >= FORCE_THRESHOLD:
                print(f"Force reached {current_force:.2f} N — retracting.")
                break

            if cv2.waitKey(1) & 0xFF == 27:
                print("ESC pressed — stopping.")
                break

        # Retract after each trial
        cnc.goto_z(RETRACT_Z)
        time.sleep(1)

        pd.DataFrame(force_reader.samples).to_csv(force_path, index=False)

        print(f"Saved {frame_idx} frames in {loc_dir}")
        print("Saved force data")

    cap.release()
    cv2.destroyAllWindows()
    force_reader.stop()

    # Final retract
    cnc.goto_z(RETRACT_Z)
    time.sleep(1)
    cnc.close()

    print("✅ Completed all 17 Z-only palpation trials (no tumor).")

if __name__ == "__main__":
    main()