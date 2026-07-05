import serial, time, re

PORT = "COM6"
BAUD = 115200

ser = serial.Serial(
    PORT, BAUD,
    bytesize=8, parity='N', stopbits=1,
    timeout=1,
    rtscts=False, dsrdtr=False
)
ser.setDTR(True)
ser.setRTS(True)

time.sleep(0.2)

num_re = re.compile(r"[-+]?\d*\.?\d+")

while True:
    ser.write(b"?\r")          # request displayed reading
    line = ser.readline()      # responses end with \r\n
    if line:
        s = line.decode(errors="ignore").strip()
        m = num_re.search(s)
        if m:
            print(float(m.group()), "|", s)
        else:
            print("RAW:", s)
    else:
        print("No response")
    time.sleep(0.1)
