import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sign_labels import SIGN_LABELS

model = load_model("model/traffic_sign_model.keras")

folder = os.path.join("dataset", "Train", "5")   # class 5 = Speed limit (80 km/h)
files = sorted(os.listdir(folder))[:5]

for name in files:
    img = cv2.imread(os.path.join(folder, name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (32, 32))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    probs = model(img, training=False).numpy()[0]
    class_id = int(np.argmax(probs))
    print(name, "->", class_id, SIGN_LABELS[class_id], round(float(probs[class_id]) * 100, 1), "%")