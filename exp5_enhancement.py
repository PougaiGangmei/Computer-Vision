import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

# Convert to grayscale for enhancement demo
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# 1. Smoothing (Noise Reduction)
# -----------------------------
# a) Averaging filter
avg_blur = cv2.blur(gray, (5, 5))

# b) Gaussian filter
gauss_blur = cv2.GaussianBlur(gray, (5, 5), 0)

# -----------------------------
# 2. Sharpening
# -----------------------------
# Sharpening kernel
kernel_sharp = np.array([[0, -1,  0],
                         [-1, 5, -1],
                         [0, -1,  0]])

sharpened = cv2.filter2D(gray, -1, kernel_sharp)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp5_gray.jpg", gray)
cv2.imwrite("exp5_avg_blur.jpg", avg_blur)
cv2.imwrite("exp5_gauss_blur.jpg", gauss_blur)
cv2.imwrite("exp5_sharpened.jpg", sharpened)

print("Saved enhancement results.")

# -----------------------------
# Combine for display
# -----------------------------
h, w = gray.shape

top = np.hstack((gray, avg_blur))
bottom = np.hstack((gauss_blur, sharpened))
combined = np.vstack((top, bottom))

# -----------------------------
# Auto resize to fit screen
# -----------------------------
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]

scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 5: Enhancement", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 5: Enhancement", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()

