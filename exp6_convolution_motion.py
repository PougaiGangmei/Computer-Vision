import cv2
import numpy as np

# Read image
img = cv2.imread("images/sample.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# 1. Convolution Filtering
# -----------------------------

# a) Box blur kernel (averaging)
kernel_box = np.ones((5, 5), np.float32) / 25
box_blur = cv2.filter2D(gray, -1, kernel_box)

# b) Sharpen kernel
kernel_sharp = np.array([[0, -1,  0],
                         [-1, 5, -1],
                         [0, -1,  0]])
sharp = cv2.filter2D(gray, -1, kernel_sharp)

# -----------------------------
# 2. Motion Blur Simulation
# -----------------------------
size = 15  # length of motion
kernel_motion = np.zeros((size, size))
kernel_motion[int((size - 1) / 2), :] = np.ones(size)
kernel_motion = kernel_motion / size

motion_blur = cv2.filter2D(gray, -1, kernel_motion)

# -----------------------------
# Save outputs
# -----------------------------
cv2.imwrite("exp6_gray.jpg", gray)
cv2.imwrite("exp6_box_blur.jpg", box_blur)
cv2.imwrite("exp6_sharp.jpg", sharp)
cv2.imwrite("exp6_motion_blur.jpg", motion_blur)

print("Saved: exp6_gray.jpg, exp6_box_blur.jpg, exp6_sharp.jpg, exp6_motion_blur.jpg")

# -----------------------------
# Combine for display
# -----------------------------
top = np.hstack((gray, box_blur))
bottom = np.hstack((sharp, motion_blur))
combined = np.vstack((top, bottom))

# Auto fit to screen
screen_w, screen_h = 1280, 800
hc, wc = combined.shape[:2]
scale = min(screen_w / wc, screen_h / hc)
combined_fit = cv2.resize(combined, (int(wc * scale), int(hc * scale)))

cv2.namedWindow("Experiment 6: Convolution & Motion Blur", cv2.WINDOW_NORMAL)
cv2.imshow("Experiment 6: Convolution & Motion Blur", combined_fit)
cv2.waitKey(0)
cv2.destroyAllWindows()
