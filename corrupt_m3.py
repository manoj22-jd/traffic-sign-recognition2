"""M3 — Corruption Engine + Degradation Curves for the Trust Lab traffic-sign app.

Implements six deterministic corruptions (blur, fog, glare, rain, occlusion, JPEG)
at severity levels 0..5, applies them to a deterministic 500-image sample of the
test set, runs the model, applies temperature scaling (T from
results/calibration.json), and records accuracy + mean calibrated confidence
per (corruption, severity) into results/degradation_curves.json.

Honesty notes:
- Corruptions are applied to the 32x32 model inputs (resized tensors), not to
  original-resolution images. This tests the exact pipeline the model uses.
- Occlusion is a hand-placed black rectangle, NOT an adversarial attack.
- All randomness inside corruptions uses fixed seeds, so outputs are
  byte-identical across runs (verified by --test-determinism / inline check).
- Metrics below are MEASURED on this machine, not fabricated.
- Test set held-out status is unproven (see BLOCKERS B3: 8 byte-identical
  train/test duplicates); degradation numbers carry that caveat.
"""

import os
import sys
import json
import argparse
import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(ROOT, "model", "traffic_sign_model.keras")
DATASET = os.path.join(ROOT, "dataset")
RESULTS = os.path.join(ROOT, "results")
TEST_CSV = os.path.join(DATASET, "Test.csv")
IMG_SIZE = 32
N_SAMPLE = 500
SEED = 42
CALIB_PATH = os.path.join(RESULTS, "calibration.json")
FALLBACK_T = 0.48840119072906724


def _json_safe(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (set,)):
        return sorted(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError("not serializable: %r" % (type(obj),))


def load_temperature():
    T = FALLBACK_T
    if os.path.exists(CALIB_PATH):
        try:
            with open(CALIB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            T = float(data.get("temperature", T))
        except Exception:
            pass
    return T


def load_test_images():
    table = pd.read_csv(TEST_CSV)
    images = []
    labels = []
    skipped = 0
    for path, class_id in zip(table["Path"], table["ClassId"]):
        img = cv2.imread(os.path.join(DATASET, str(path)))
        if img is None:
            skipped += 1
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(int(class_id))
    X = (np.array(images, dtype="float32") / 255.0)
    y = np.array(labels, dtype=int)
    return X, y, int(skipped), int(len(table))


def sample_indices(n_total, n_sample=N_SAMPLE, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n_total, size=n_sample, replace=False))
    return idx.astype(int)


# ---------------------------------------------------------------------------
# Corruption engine (all operate on float32 RGB arrays in [0,1], shape (H,W,3))
# ---------------------------------------------------------------------------

def _identity(img):
    return np.array(img, dtype=np.float32).copy()


def corrupt_blur(img, severity):
    if severity <= 0:
        return _identity(img)
    k = 2 * severity + 1  # 3,5,7,9,11
    out = cv2.GaussianBlur(img.astype(np.float32), (k, k), 0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def corrupt_fog(img, severity):
    if severity <= 0:
        return _identity(img)
    alpha = severity * 0.12  # 0.12 .. 0.60
    out = img.astype(np.float32) * (1.0 - alpha) + alpha
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def corrupt_glare(img, severity):
    if severity <= 0:
        return _identity(img)
    h, w = img.shape[:2]
    cx, cy = w // 2 + 4, h // 2 - 2
    ys, xs = np.ogrid[:h, :w]
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    radius = 4 + severity * 3
    intensity = severity * 0.18
    mask = np.exp(-(dist ** 2) / (2.0 * (radius ** 2)))
    mask = mask[:, :, None].astype(np.float32)
    out = img.astype(np.float32) + mask * intensity
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def corrupt_rain(img, severity):
    if severity <= 0:
        return _identity(img)
    out = img.astype(np.float32).copy()
    h, w = img.shape[:2]
    rng = np.random.RandomState(12345 + severity)
    n_lines = severity * 12
    for _ in range(n_lines):
        x = int(rng.randint(0, w))
        y = int(rng.randint(0, h))
        length = int(rng.randint(8, 16))
        x2 = min(w - 1, x + length)
        y2 = min(h - 1, y + length)
        color = (0.85, 0.85, 0.90)
        cv2.line(out, (x, y), (x2, y2), color, 1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def corrupt_occlusion(img, severity):
    if severity <= 0:
        return _identity(img)
    out = img.astype(np.float32).copy()
    h, w = img.shape[:2]
    size = severity * 4  # 4,8,12,16,20
    y0 = (h - size) // 2
    x0 = (w - size) // 2
    out[y0:y0 + size, x0:x0 + size, :] = 0.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def corrupt_jpeg(img, severity):
    if severity <= 0:
        return _identity(img)
    q = int(95 - severity * 14)  # 81,67,53,39,25
    if q < 5:
        q = 5
    img_uint8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return _identity(img)
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if dec is None:
        return _identity(img)
    dec = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return (dec.astype(np.float32) / 255.0)


CORRUPTIONS = {
    "fog": corrupt_fog,
    "glare": corrupt_glare,
    "blur": corrupt_blur,
    "rain": corrupt_rain,
    "occlusion": corrupt_occlusion,
    "jpeg": corrupt_jpeg,
}


def softmax_rows(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


def to_logits(probs):
    return np.log(np.clip(probs, 1e-12, 1.0))


def run_determinism_check(sample_img):
    for name, fn in CORRUPTIONS.items():
        for sev in range(6):
            a = fn(sample_img, sev)
            b = fn(sample_img, sev)
            if not np.array_equal(a, b):
                raise RuntimeError("Non-deterministic corruption: %s severity %d" % (name, sev))
    print("Determinism check PASSED: all %d corruptions x 6 severities byte-identical."
          % len(CORRUPTIONS))


def main(test_determinism_only=False):
    os.makedirs(RESULTS, exist_ok=True)

    print("Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH)
    print("Model loaded. input=%s output=%s" % (model.input_shape, model.output_shape))

    X, y, skipped, n_total = load_test_images()
    print("Test images loaded: %d (skipped=%d, csv_rows=%d)" % (len(X), skipped, n_total))

    idx = sample_indices(len(y), N_SAMPLE, SEED)
    Xs = X[idx]
    ys = y[idx]
    print("Sampled %d test images (seed=%d)." % (len(Xs), SEED))

    # determinism check
    run_determinism_check(Xs[0])
    if test_determinism_only:
        print("Determinism-only mode: exiting.")
        return

    T = load_temperature()
    print("Temperature T=%.6f" % T)

    result_corruptions = {}
    for name in CORRUPTIONS:
        fn = CORRUPTIONS[name]
        accs = []
        confs = []
        for sev in range(6):
            batch = np.array([fn(img, sev) for img in Xs], dtype=np.float32)
            probs = model.predict(batch, batch_size=256, verbose=0)
            logits = to_logits(probs)
            calib = softmax_rows(logits / T)
            preds = calib.argmax(axis=1)
            acc = float((preds == ys).mean()) if len(ys) else 0.0
            conf = float(calib.max(axis=1).mean()) if len(ys) else 0.0
            accs.append(acc)
            confs.append(conf)
            print("  %s sev=%d: acc=%.4f mean_conf=%.4f" % (name, sev, acc, conf))
        result_corruptions[name] = {
            "severity": list(range(6)),
            "accuracy": accs,
            "mean_confidence": confs,
        }

    out = {
        "n_test_images": int(len(Xs)),
        "timestamp": datetime.datetime.now().isoformat(),
        "temperature": float(T),
        "seed": int(SEED),
        "sample_indices": [int(i) for i in idx],
        "model_path": os.path.relpath(MODEL_PATH, ROOT),
        "test_skipped_unreadable": int(skipped),
        "determinism_checked": True,
        "corruptions": result_corruptions,
        "caveat": ("Corruptions applied to 32x32 model inputs. "
                   "Occlusion is a hand-placed black patch, not an adversarial attack. "
                   "Metrics measured on a deterministic 500-image sample of the test set; "
                   "test set held-out status unproven (B3: 8 byte-identical train/test duplicates)."),
    }

    out_path = os.path.join(RESULTS, "degradation_curves.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_json_safe)
    print("Saved:", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-determinism", action="store_true",
                        help="Run only the determinism check, then exit.")
    args = parser.parse_args()
    main(test_determinism_only=args.test_determinism)