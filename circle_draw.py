import cv2
import json
import argparse

# GLOBAL STATE
drawing = False
center = None
radius = 0

def mouse_callback(event, x, y, flags, param):
    global drawing, center, radius

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        center = (x, y)
        radius = 0

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        dx = x - center[0]
        dy = y - center[1]
        radius = int((dx**2 + dy**2) ** 0.5)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        dx = x - center[0]
        dy = y - center[1]
        radius = int((dx**2 + dy**2) ** 0.5)

def main():
    global center, radius   # 🔴 FIX IS HERE

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="circle_data_reconstruction.json")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise ValueError("Image not found")

    cv2.namedWindow("Draw Circle", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Draw Circle", mouse_callback)

    while True:
        display = img.copy()

        # LIVE CIRCLE DISPLAY
        if center is not None and radius > 0:
            cv2.circle(display, center, radius, (0, 0, 255), 2)
            cv2.circle(display, center, 3, (0, 255, 0), -1)
            cv2.putText(
                display,
                f"Center: {center}, Radius: {radius}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        cv2.imshow("Draw Circle", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s") and center is not None and radius > 0:
            data = {
                "cx": int(center[0]),
                "cy": int(center[1]),
                "radius": int(radius)
            }
            with open(args.out, "w") as f:
                json.dump(data, f, indent=2)
            print("Saved circle:", data)
            break

        if key == ord("r"):
            center = None
            radius = 0

        if key == ord("q"):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
