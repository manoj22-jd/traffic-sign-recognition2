import cv2
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
from sign_labels import SIGN_LABELS

MODEL_PATH = "model/traffic_sign_model.keras"
IMG_SIZE = 32
CONFIDENCE_THRESHOLD = 0.80
BOX_SIZE = 240   # size of the scan box in pixels

print("Loading model... please wait")
model = load_model(MODEL_PATH)
print("Model loaded.")

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("ERROR: Could not open the webcam.")
    raise SystemExit

recent = deque(maxlen=5)   # last 5 predictions, to make the result steady
print("Webcam started. Put the sign inside the box. Press Q to quit.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("ERROR: Could not read a frame from the webcam.")
        break

    height, width = frame.shape[:2]
    x1 = (width - BOX_SIZE) // 2
    y1 = (height - BOX_SIZE) // 2
    x2 = x1 + BOX_SIZE
    y2 = y1 + BOX_SIZE

    crop = frame[y1:y2, x1:x2]

    # Same preparation as training: BGR->RGB, resize 32x32, divide by 255
    img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    preview = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    preview = cv2.resize(preview, (256, 256), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("What the CNN sees", preview)

    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    probs = model(img, training=False).numpy()[0]
    recent.append(probs)
    avg = np.mean(recent, axis=0)

    class_id = int(np.argmax(avg))
    confidence = float(avg[class_id])

    if confidence >= CONFIDENCE_THRESHOLD:
        text = f"{SIGN_LABELS[class_id]} ({confidence * 100:.0f}%)"
        color = (0, 255, 0)
    else:
        text = f"Unknown ({confidence * 100:.0f}%)"
        color = (0, 165, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Traffic Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Webcam stopped.")