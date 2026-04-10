import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model (vehicle detection)
model = YOLO("yolov8n.pt")

# Lane detection function
def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = edges.shape
    mask = np.zeros_like(edges)

    # Triangle region of interest
    polygon = np.array([[
        (0, height),
        (width, height),
        (width//2, height//2)
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(cropped_edges, 2, np.pi/180, 100,
                            minLineLength=40, maxLineGap=50)

    line_image = np.zeros_like(frame)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

# Open video
cap = cv2.VideoCapture("video3.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for faster processing
    frame = cv2.resize(frame, (640, 480))

    # Step 1: Lane detection
    lane_frame = detect_lanes(frame)

    # Step 2: Vehicle detection
    results = model(lane_frame)
    final_frame = results[0].plot()

    # Display
    cv2.imshow("Lane + Vehicle Detection", final_frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()