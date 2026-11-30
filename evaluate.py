import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model
from sign_labels import SIGN_LABELS

IMG_SIZE = 32
DATASET = "dataset"

os.makedirs("results", exist_ok=True)

print("Loading model...")
model = load_model("model/traffic_sign_model.keras")

print("Reading Test.csv...")
table = pd.read_csv(os.path.join(DATASET, "Test.csv"))

images = []
labels = []
for path, class_id in zip(table["Path"], table["ClassId"]):
    img = cv2.imread(os.path.join(DATASET, path))
    if img is None:
        continue
    # Same preparation as training: BGR->RGB, resize 32x32, divide by 255
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    images.append(img)
    labels.append(int(class_id))

X = np.array(images, dtype="float32") / 255.0
y_true = np.array(labels)
print("Test images loaded:", len(X))

print("Predicting... please wait")
probs = model.predict(X, batch_size=256, verbose=0)
y_pred = np.argmax(probs, axis=1)

accuracy = accuracy_score(y_true, y_pred)
print("Test accuracy:", round(accuracy * 100, 2), "%")

report = classification_report(
    y_true, y_pred,
    labels=list(range(43)),
    target_names=SIGN_LABELS,
    digits=3,
    zero_division=0,
)
print(report)

with open("results/classification_report.txt", "w", encoding="utf-8") as f:
    f.write("Test images: " + str(len(X)) + "\n")
    f.write("Test accuracy: " + str(round(accuracy * 100, 2)) + " %\n\n")
    f.write(report)

cm = confusion_matrix(y_true, y_pred, labels=list(range(43)))
plt.figure(figsize=(10, 9))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.title("Confusion Matrix (Test set)")
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.close()

print("Saved: results/classification_report.txt")
print("Saved: results/confusion_matrix.png")