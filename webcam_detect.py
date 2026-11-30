import cv2
import numpy as np

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open the webcam.")
    raise SystemExit

print("Colour detection started. Press Q on a video window to quit.")

kernel = np.ones((5, 5), np.uint8)

while True:
    ok, frame = camera.read()
    if not ok:
        print("ERROR: Could not read a frame from the webcam.")
        break

    # Convert to HSV colour space (better for finding colours)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Red appears at both ends of the HSV colour scale
    red_low = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    red_high = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 100, 40), (130, 255, 255))

    mask = red_low | red_high | blue

    # Remove tiny noise and fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        if cv2.contourArea(c) < 1500:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ratio = w / h
        # Traffic signs are roughly square
        if 0.6 < ratio < 1.5:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Traffic Sign Webcam", frame)
    cv2.imshow("Colour Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Colour detection stopped.")