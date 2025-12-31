import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_f = np.float32(gray)

# -----------------------------
# 1. Harris Corner Detection
# -----------------------------
harris = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=0.04)
harris = cv2.dilate(harris, None)

img_harris = img.copy()
img_harris[harris > 0.01 * harris.max()] = [0, 0, 255]  # mark in red

# -----------------------------
# 2. SIFT Keypoint Detection
# -----------------------------
try:
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    img_sift = cv2.drawKeypoints(img, keypoints, None,
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
except:
    print("SIFT not available in your OpenCV build.")
    img_sift = img.copy()

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp7_harris.jpg", img_harris)
cv2.imwrite("exp7_sift.jpg", img_sift)
print("Saved: exp7_harris.jpg and exp7_sift.jpg")

# -----------------------------
# Combine for display
# -----------------------------
h, w = img.shape[:2]
img_harris_r = cv2.resize(img_harris, (w, h))
img_sift_r = cv2.resize(img_sift, (w, h))

combined = np.hstack((img_harris_r, img_sift_r))

# Auto fit to screen
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]
scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 7: Harris (Left) | SIFT (Right)", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 7: Harris (Left) | SIFT (Right)", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()
