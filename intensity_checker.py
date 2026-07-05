import cv2
import numpy as np

# --- Parameters ---
BLOCK_SIZE = 50
CAMERA_INDEX = 0

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # Number of blocks
        num_blocks_y = height // BLOCK_SIZE
        num_blocks_x = width // BLOCK_SIZE

        # Store block intensities
        block_intensities = np.zeros((num_blocks_y, num_blocks_x))

        for by in range(num_blocks_y):
            for bx in range(num_blocks_x):

                y = by * BLOCK_SIZE
                x = bx * BLOCK_SIZE

                block = gray[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]
                avg_intensity = np.mean(block)

                block_intensities[by, bx] = avg_intensity

                # Draw grid
                cv2.rectangle(frame,
                              (x, y),
                              (x + BLOCK_SIZE, y + BLOCK_SIZE),
                              (0, 255, 0), 1)

                # Overlay block intensity
                cv2.putText(frame,
                            f"{int(avg_intensity)}",
                            (x + 5, y + 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 255),
                            1)

        # -------- GLOBAL AVERAGE --------
        global_avg = np.mean(block_intensities)
        print(f"Global Average Intensity: {global_avg:.2f}")

        cv2.putText(frame,
                    f"Global Avg: {global_avg:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2)

        # -------- HEATMAP --------
        # Create empty heatmap image same size as frame
        heatmap_image = np.zeros_like(gray)

        for by in range(num_blocks_y):
            for bx in range(num_blocks_x):

                y = by * BLOCK_SIZE
                x = bx * BLOCK_SIZE

                intensity = block_intensities[by, bx]

                heatmap_image[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = intensity

        # Normalize properly
        heatmap_norm = cv2.normalize(heatmap_image, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_uint8 = heatmap_norm.astype(np.uint8)

        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # -------- DISPLAY --------
        cv2.imshow("Original with Blocks", frame)
        cv2.imshow("Heatmap Overlay", heatmap_color)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
