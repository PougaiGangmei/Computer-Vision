import cv2
from ultralytics import YOLO
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

(h, w) = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# 1. Traditional: Haar Cascade (Face)
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml")

faces = face_cascade.detectMultiScale(gray, 1.3, 5)

img_haar = img.copy()
for (x, y, fw, fh) in faces:
    cv2.rectangle(img_haar, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
    cv2.putText(img_haar, "Face", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# -----------------------------
# 2. Deep Learning: YOLOv8
# -----------------------------
# This will auto-download yolov8n.pt on first run
model = YOLO("yolov8n.pt")

results = model(img)[0]

img_yolo = img.copy()
for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])
    cls = int(box.cls[0])
    label = f"{model.names[cls]} {conf:.2f}"

    if conf > 0.4:
        cv2.rectangle(img_yolo, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_yolo, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp10_haar_faces.jpg", img_haar)
cv2.imwrite("exp10_yolo_objects.jpg", img_yolo)
print("Saved: exp10_haar_faces.jpg and exp10_yolo_objects.jpg")

# -----------------------------
# Combine for display
# -----------------------------
combined = np.hstack((img_haar, img_yolo))

# Auto fit to screen
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]
scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 10: Haar (Left) | YOLOv8 (Right)", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 10: Haar (Left) | YOLOv8 (Right)", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()
