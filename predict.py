import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sign_labels import SIGN_LABELS

MODEL_PATH = "model/traffic_sign_model.keras"
IMG_SIZE = 32
CONFIDENCE_THRESHOLD = 0.80

_model = None


def get_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model file not found: " + MODEL_PATH)
        _model = load_model(MODEL_PATH)
    return _model


def prepare_image(image_rgb):
    """Same preparation as training: resize to 32x32, divide by 255.
    The image must already be in RGB colour order."""
    img = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def predict_image(image_rgb):
    """Returns (class_id, sign_name, confidence, status)."""
    model = get_model()
    probs = model(prepare_image(image_rgb), training=False).numpy()[0]
    class_id = int(np.argmax(probs))
    confidence = float(probs[class_id])
    if confidence >= CONFIDENCE_THRESHOLD:
        return class_id, SIGN_LABELS[class_id], confidence, "Recognised"
    return class_id, "Unknown", confidence, "Low confidence"


def predict_file(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Could not read image: " + path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return predict_image(img)


if __name__ == "__main__":
    test_folder = os.path.join("dataset", "Train", "14")   # class 14 = Stop
    first_file = sorted(os.listdir(test_folder))[0]
    result = predict_file(os.path.join(test_folder, first_file))
    print("Test image:", first_file)
    print("Result:", result)