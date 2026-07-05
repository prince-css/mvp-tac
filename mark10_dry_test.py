import serial
import time

ser = serial.Serial("COM6", 115200, timeout=1)
time.sleep(1)

print("Reading raw data from COM6...\n")

while True:
    line = ser.readline()
    if line:
        print("RAW:", line)