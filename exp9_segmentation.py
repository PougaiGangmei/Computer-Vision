import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# 1. Classical: Global Thresholding
# -----------------------------
_, thresh = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# -----------------------------
# 2. Classical: Region-based (Watershed)
# -----------------------------
# Noise removal
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

# Sure background
sure_bg = cv2.dilate(opening, kernel, iterations=3)

# Distance transform for sure foreground
dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)

sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)

# Marker labeling
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

markers = cv2.watershed(img, markers)
watershed_img = img.copy()
watershed_img[markers == -1] = [0, 0, 255]  # boundaries in red

# -----------------------------
# 3. Learning-based: K-means Clustering
# -----------------------------
Z = img.reshape((-1, 3))
Z = np.float32(Z)

K = 3
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
_, labels, centers = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

centers = np.uint8(centers)
seg_kmeans = centers[labels.flatten()]
seg_kmeans = seg_kmeans.reshape(img.shape)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp9_thresh.jpg", thresh)
cv2.imwrite("exp9_watershed.jpg", watershed_img)
cv2.imwrite("exp9_kmeans.jpg", seg_kmeans)
print("Saved: exp9_thresh.jpg, exp9_watershed.jpg, exp9_kmeans.jpg")

# -----------------------------
# Combine for display
# -----------------------------
h, w = gray.shape
thresh_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

top = np.hstack((img, thresh_bgr))
bottom = np.hstack((watershed_img, seg_kmeans))
combined = np.vstack((top, bottom))

# Auto fit to screen
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]
scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 9: Segmentation (Original | Threshold | Watershed | K-means)",
                cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 9: Segmentation (Original | Threshold | Watershed | K-means)", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()
