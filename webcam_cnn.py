import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sign_labels import SIGN_LABELS

MODEL_PATH = "model/traffic_sign_model.keras"
IMG_SIZE = 32
CONFIDENCE_THRESHOLD = 0.80
MIN_AREA = 1500

print("Loading model... please wait")
model = load_model(MODEL_PATH)
print("Model loaded.")

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("ERROR: Could not open the webcam.")
    raise SystemExit

kernel = np.ones((5, 5), np.uint8)
print("Webcam started. Press Q on the video window to quit.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("ERROR: Could not read a frame from the webcam.")
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    red_high = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 100, 40), (130, 255, 255))
    mask = red_low | red_high | blue
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.6 < w / h < 1.5):
            continue

        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            continue

        # Same preparation as training: BGR->RGB, resize 32x32, divide by 255
        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Show what the CNN sees (enlarged for viewing only)
        preview = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        preview = cv2.resize(preview, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("What the CNN sees", preview)

        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        probs = model.predict(img, verbose=0)[0]
        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])

        if confidence >= CONFIDENCE_THRESHOLD:
            text = f"{SIGN_LABELS[class_id]} ({confidence * 100:.0f}%)"
            color = (0, 255, 0)
        else:
            text = f"Unknown ({confidence * 100:.0f}%)"
            color = (0, 165, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Traffic Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Webcam stopped.")