import cv2

# -----------------------------
# Part 1: Image Reading & Display
# -----------------------------
img = cv2.imread("images/sample.jpg", cv2.IMREAD_COLOR)

if img is None:
    print("Error: Image not found!")
else:
    cv2.imshow("Original Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# -----------------------------
# Part 2: Video Capture, Display & Save
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access camera")
    exit()

# Get frame properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (width, height))

print("Recording started... Press 'q' to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    out.write(frame)           # Save frame to file
    cv2.imshow("Live Video", frame)  # Display

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Recording saved as output.avi")
