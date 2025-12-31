import cv2
import numpy as np

img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)

low_thresh = 50
high_thresh = 150
edges = cv2.Canny(blur, low_thresh, high_thresh)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp4_gray.jpg", gray)
cv2.imwrite("exp4_edges.jpg", edges)

print("Saved: exp4_gray.jpg and exp4_edges.jpg")

# -----------------------------
# Display outputs
# -----------------------------
cv2.imshow("Grayscale", gray)
cv2.imshow("Edges", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()
