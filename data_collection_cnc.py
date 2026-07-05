import os
import time
import cv2
import json
import serial
import numpy as np
import pandas as pd
from datetime import datetime
import threading
import re

# ============================================================
# CONFIG
# ============================================================

# CNC
CNC_PORT = "COM3"
CNC_BAUD = 115200
FEED_XY = 100
FEED_Z = 50

Z_START = -8.5
Z_MAX_PRESS = -12.000   # max safe limit
PRESS_DURATION = 60.0   # seconds to slowly press
RETRACT_Z = Z_START

# Force gauge
FORCE_PORT = "COM6"
FORCE_BAUD = 115200
FORCE_THRESHOLD = 2.5  # stop at this force
FORCE_REGEX = re.compile(r"[-+]?\d*\.?\d+")

# Camera
CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
FPS = 30

# Output
OUT_DIR = "./auto_palpation_17points"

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
                # Request reading
                self.ser.write(b"?\r")

                line = self.ser.readline()
                if line:
                    s = line.decode(errors="ignore").strip()
                    m = self.num_re.search(s)
                    if m:
                        f = float(m.group())
                        self.force = f
                        self.samples.append({
                            "t": time.time(),
                            "force_n": f
                        })

                time.sleep(0.05)  # 20 Hz polling

            except Exception as e:
                print("Force read error:", e)

    def get_force(self):
        return self.force

    def stop(self):
        self.running = False
        self.ser.close()

# ============================================================
# CNC CONTROL
# ============================================================

class CNC:
    def __init__(self):
        self.ser = serial.Serial(CNC_PORT, CNC_BAUD, timeout=1)
        time.sleep(2)

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())
        time.sleep(0.2)

    def goto_xy(self, x, y):
        self.send("G90")
        self.send(f"G0 X{x:.3f} Y{y:.3f} F{FEED_XY}")

    def goto_z(self, z):
        self.send("G90")
        self.send(f"G0 Z{z:.3f} F{FEED_Z}")
    
    

    def close(self):
        self.ser.close()

def auto_zero(force_reader, duration=1.0):
        """
        Collect force readings for `duration` seconds and
        return the average as zero offset.
        """
        print("Zeroing force...")

        samples = []
        start = time.time()

        while time.time() - start < duration:
            f = force_reader.get_force()
            samples.append(f)
            time.sleep(0.02)

        offset = np.mean(samples)
        print(f"Zero offset: {offset:.4f} N")

        return offset

# ============================================================
# GENERATE 17 LOCATIONS
# ============================================================

def generate_positions():
    pts = [(0, 0)]  # center

    for r in [1.0, 2.0]:
        pts += [
            ( r, 0), (-r, 0), (0, r), (0, -r),  # cardinal
            ( r, r), (-r, r), (r, -r), (-r, -r) # diagonals
        ]

    return pts

# ============================================================
# MAIN AUTOMATION
# ============================================================

def main():

    os.makedirs(OUT_DIR, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    cnc = CNC()
    HOME_X = 0.0
    HOME_Y = 0.0
    HOME_Z = 0.0

    force_reader = ForceReader()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    positions = generate_positions()

    for idx, (x, y) in enumerate(positions):

        print(f"\n=== Location {idx+1}/17 : X={x} mm Y={y} mm ===")

        cnc.goto_z(RETRACT_Z)
        cnc.goto_xy(x, y)
        time.sleep(1)

        zero_offset = auto_zero(force_reader, duration=1.5)

        # Create location folder
        loc_dir = os.path.join(run_dir, f"loc_{idx+1:02d}")
        os.makedirs(loc_dir, exist_ok=True)

        force_path = os.path.join(loc_dir, "force.csv")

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
            current_force = raw_force - zero_offset
            current_force = max(current_force, 0.0)
            elapsed = time.time() - start_time

            # Slow linear press over 30 sec
            if elapsed <= PRESS_DURATION:
                progress = elapsed / PRESS_DURATION
                z_current = Z_START + (Z_MAX_PRESS - Z_START) * progress
                cnc.goto_z(z_current)

            # Save frame
            frame_filename = os.path.join(
                loc_dir, f"frame_{frame_idx:04d}.jpg"
            )

            cv2.putText(frame,
                        f"Force: {current_force:.2f} N",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

            cv2.imwrite(frame_filename, frame)
            frame_idx += 1

            cv2.imshow("Auto Palpation", frame)

            # Stop when threshold reached
            if current_force >= FORCE_THRESHOLD:
                print(f"Force reached {current_force:.2f} N — retracting.")
                break

            if cv2.waitKey(1) & 0xFF == 27:
                break

        # Retract immediately
        cnc.goto_z(RETRACT_Z)
        time.sleep(1)

        pd.DataFrame(force_reader.samples).to_csv(force_path, index=False)

        print(f"Saved {frame_idx} frames in {loc_dir}")
        print(f"Saved force data")

    cap.release()
    cv2.destroyAllWindows()
    force_reader.stop()

    print("\nReturning to start position...")

    cnc.goto_z(RETRACT_Z)
    time.sleep(1)
    cnc.goto_xy(HOME_X, HOME_Y)
    time.sleep(1)
    cnc.goto_z(HOME_Z)
    time.sleep(1)

    cnc.close()
    print("✅ Completed all 17 locations.")
if __name__ == "__main__":
    main()