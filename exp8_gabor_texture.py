import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# Create Gabor filter bank
# -----------------------------
kernels = []
ksize = 21
for theta in np.arange(0, np.pi, np.pi / 4):  # orientations
    kernel = cv2.getGaborKernel((ksize, ksize),
                                sigma=4.0,
                                theta=theta,
                                lambd=10.0,
                                gamma=0.5,
                                psi=0,
                                ktype=cv2.CV_32F)
    kernels.append(kernel)

# -----------------------------
# Apply filters and get max response
# -----------------------------
responses = []
for kernel in kernels:
    fimg = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
    responses.append(fimg)

# Take maximum response at each pixel
gabor_max = np.max(np.stack(responses, axis=-1), axis=-1)

# Normalize for display
gabor_norm = cv2.normalize(gabor_max, None, 0, 255, cv2.NORM_MINMAX)
gabor_norm = np.uint8(gabor_norm)

# -----------------------------
# Simple segmentation by thresholding
# -----------------------------
_, segmented = cv2.threshold(gabor_norm, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp8_gray.jpg", gray)
cv2.imwrite("exp8_gabor_response.jpg", gabor_norm)
cv2.imwrite("exp8_segmented.jpg", segmented)
print("Saved: exp8_gray.jpg, exp8_gabor_response.jpg, exp8_segmented.jpg")

# -----------------------------
# Combine for display
# -----------------------------
top = np.hstack((gray, gabor_norm))
bottom = np.hstack((segmented, segmented))
combined = np.vstack((top, bottom))

# Auto fit to screen
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]
scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 8: Gabor Texture Segmentation", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 8: Gabor Texture Segmentation", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()
