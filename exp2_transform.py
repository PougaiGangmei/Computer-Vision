import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

(h, w) = img.shape[:2]

# -----------------------------
# 1. Scaling
# -----------------------------
scaled = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
scaled = cv2.resize(scaled, (w, h))  # resize back for stacking

# -----------------------------
# 2. Translation
# -----------------------------
tx, ty = 100, 50
M_translate = np.float32([[1, 0, tx],
                          [0, 1, ty]])
translated = cv2.warpAffine(img, M_translate, (w, h))

# -----------------------------
# 3. Rotation
# -----------------------------
center = (w // 2, h // 2)
M_rotate = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(img, M_rotate, (w, h))

# -----------------------------
# Combine into one window
# -----------------------------
# Combine into one image
# -----------------------------
top_row = np.hstack((img, scaled))
bottom_row = np.hstack((translated, rotated))
combined = np.vstack((top_row, bottom_row))

# -----------------------------
# Auto resize to fit screen
# -----------------------------
screen_w, screen_h = 1280, 800   # safe size for most screens
h_c, w_c = combined.shape[:2]

scale = min(screen_w / w_c, screen_h / h_c)
combined_fit = cv2.resize(combined, (int(w_c * scale), int(h_c * scale)))

cv2.namedWindow("Experiment 2: Image Transformations", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 2: Image Transformations", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Add labels
cv2.putText(combined, "Original", (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.putText(combined, "Scaled", (w + 20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.putText(combined, "Translated", (20, h + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.putText(combined, "Rotated", (w + 20, h + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

cv2.imshow("Experiment 2: Image Transformations", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()
