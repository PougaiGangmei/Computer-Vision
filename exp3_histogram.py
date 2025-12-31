import cv2
import numpy as np
from matplotlib import pyplot as plt

# Read image in grayscale
img = cv2.imread("images/sample.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
    exit()

# -----------------------------
# Original Image & Histogram
# -----------------------------
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

# -----------------------------
# Histogram Equalization
# -----------------------------
equalized = cv2.equalizeHist(img)
hist_eq = cv2.calcHist([equalized], [0], None, [256], [0, 256])

# -----------------------------
# Display images using OpenCV
# -----------------------------
cv2.imshow("Original Grayscale Image", img)
cv2.imshow("Equalized Image", equalized)

# -----------------------------
# Plot histograms using Matplotlib
# -----------------------------
plt.figure("Histogram Analysis")

plt.subplot(2, 2, 1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.title("Equalized Image")
plt.imshow(equalized, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.title("Histogram - Original")
plt.plot(hist)
plt.xlim([0, 256])

plt.subplot(2, 2, 4)
plt.title("Histogram - Equalized")
plt.plot(hist_eq)
plt.xlim([0, 256])

plt.tight_layout()
plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()
