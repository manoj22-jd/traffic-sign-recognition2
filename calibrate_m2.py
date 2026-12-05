"""M2 — Calibration + Abstention for the Trust Lab traffic-sign app.

Splits ``dataset/Train.csv`` into an 80 % train / 20 % validation split with a
fixed seed (42), runs the model on the validation set to obtain raw
probabilities, fits a single Temperature Scaling parameter (T) by minimizing
negative log-likelihood, computes Expected Calibration Error (ECE) before and
after calibration, chooses an abstention (reject) threshold on the validation
set, then applies T + threshold to the held-out test set and writes
``results/calibration.json``.

Notes / honesty:
- scipy and scikit-learn are NOT installed in this environment (and there is no
  network access), so the split is implemented with numpy (stratified by class,
  per-class seeded shuffle) and temperature is fit with a dependency-free 1-D
  golden-section search. This is deterministic and reproducible but is NOT
  bit-identical to sklearn's ``train_test_split``.
- The model's final layer is softmax, so logits are recovered as ``log(p)``
  (shift-invariant, so temperature scaling on recovered logits is equivalent).
- The validation split is derived from the TRAINING data, not an independent
  held-out set; the test set's held-out status is unproven (see BLOCKERS B3,
  8 byte-identical train/test duplicates). Test metrics below carry that caveat.
- ECE uses 15 equal-width confidence bins.

Paths are resolved relative to this file so the script runs from any cwd.
"""

import os
import sys
import json
import datetime
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

import predict  # noqa: E402

MODEL_PATH = os.path.join(ROOT, "model", "traffic_sign_model.keras")
DATASET = os.path.join(ROOT, "dataset")
RESULTS = os.path.join(ROOT, "results")
TRAIN_CSV = os.path.join(DATASET, "Train.csv")
TEST_CSV = os.path.join(DATASET, "Test.csv")
IMG_SIZE = 32
SEED = 42
VAL_FRACTION = 0.2
ECE_BINS = 15
ABSTENTION_TARGET_COVERAGE = 0.95
TEMP_LO = 0.1
TEMP_HI = 10.0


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


def load_model_once():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found: " + MODEL_PATH)
    return load_model(MODEL_PATH)


def load_images_from_csv(csv_path):
    """Load images + labels following evaluate.py conventions. Returns (X, y)."""
    table = pd.read_csv(csv_path)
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
    X = np.array(images, dtype="float32") / 255.0
    y = np.array(labels, dtype=int)
    return X, y, int(skipped), int(len(table))


def stratified_split(y, val_fraction=VAL_FRACTION, seed=SEED):
    """Deterministic stratified 80/20 split (per-class seeded shuffle)."""
    rng = np.random.RandomState(seed)
    train_idx = []
    val_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        if n_val < 1:
            n_val = 1
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    train_idx = np.array(sorted(train_idx), dtype=int)
    val_idx = np.array(sorted(val_idx), dtype=int)
    return train_idx, val_idx


def to_logits(probs):
    return np.log(np.clip(probs, 1e-12, 1.0))


def softmax_rows(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


def nll_at_temperature(logits, labels, T):
    scaled = logits / T
    probs = softmax_rows(scaled)
    # gather true-class prob
    true_probs = probs[np.arange(len(labels)), labels]
    true_probs = np.clip(true_probs, 1e-12, 1.0)
    return float(-np.mean(np.log(true_probs)))


def fit_temperature(logits, labels):
    """Golden-section search for T in [TEMP_LO, TEMP_HI] minimizing NLL."""
    a, b = TEMP_LO, TEMP_HI
    gr = (math.sqrt(5) + 1) / 2  # golden ratio
    c = b - (b - a) / gr
    d = a + (b - a) / gr
    fc = nll_at_temperature(logits, labels, c)
    fd = nll_at_temperature(logits, labels, d)
    iters = 0
    while abs(b - a) > 1e-6 and iters < 200:
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - (b - a) / gr
            fc = nll_at_temperature(logits, labels, c)
        else:
            a = c
            c = d
            fc = fd
            d = a + (b - a) / gr
            fd = nll_at_temperature(logits, labels, d)
        iters += 1
    T = (a + b) / 2
    return float(T), int(iters)


def ece_score(probs, labels, n_bins=ECE_BINS):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    n = len(labels)
    bin_ids = np.minimum((confidences * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc_bin = float(accuracies[mask].mean())
        conf_bin = float(confidences[mask].mean())
        ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def choose_abstention_threshold_coverage(calib_conf, calib_correct, target_coverage=ABSTENTION_TARGET_COVERAGE):
    """Choose tau so that coverage (fraction accepted) ~= target_coverage.

    Accepts the top ``target_coverage`` fraction of the most confident
    validation predictions and abstains on the rest. Returns
    (tau, coverage, accuracy_accepted).
    """
    cands = np.unique(calib_conf)
    best_tau = None
    best_gap = None
    best_cov = 0.0
    best_acc = 0.0
    n = len(calib_conf)
    for tau in cands:
        mask = calib_conf >= tau
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        cov = float(cnt / n)
        acc = float(calib_correct[mask].mean()) if cnt > 0 else 0.0
        gap = abs(cov - target_coverage)
        # prefer coverage <= target when tied (slightly more abstention)
        tiebreak = 0 if cov <= target_coverage else 1
        key = (gap, tiebreak)
        if best_gap is None or key < best_gap:
            best_gap = key
            best_tau = float(tau)
            best_cov = cov
            best_acc = acc
    if best_tau is None:
        best_tau = float(calib_conf.max()) + 1e-9
        mask = calib_conf >= best_tau
        cnt = int(mask.sum())
        best_cov = float(cnt / n) if n else 0.0
        best_acc = float(calib_correct[mask].mean()) if cnt > 0 else 0.0
    return best_tau, best_cov, best_acc


def main():
    os.makedirs(RESULTS, exist_ok=True)

    print("Loading model:", MODEL_PATH)
    model = load_model_once()
    print("Model loaded. input=%s output=%s" % (model.input_shape, model.output_shape))

    # --- Load train data and split ---
    print("Loading train images from", TRAIN_CSV)
    X, y, skipped, n_total = load_images_from_csv(TRAIN_CSV)
    print("Train images loaded: %d (skipped=%d, csv_rows=%d)" % (len(X), skipped, n_total))

    train_idx, val_idx = stratified_split(y, VAL_FRACTION, SEED)
    X_val = X[val_idx]
    y_val = y[val_idx]
    print("Val split: n_val=%d (train=%d)" % (len(val_idx), len(train_idx)))

    # --- Run model on val ---
    print("Predicting on validation set...")
    probs_val_raw = model.predict(X_val, batch_size=256, verbose=0)
    logits_val = to_logits(probs_val_raw)

    ece_before = ece_score(probs_val_raw, y_val)

    # --- Fit temperature ---
    print("Fitting temperature (golden-section)...")
    T, iters = fit_temperature(logits_val, y_val)
    print("T=%.6f (iters=%d)" % (T, iters))

    probs_val_cal = softmax_rows(logits_val / T)
    ece_after = ece_score(probs_val_cal, y_val)

    # --- Abstention threshold on val ---
    val_conf = probs_val_cal.max(axis=1)
    val_pred = probs_val_cal.argmax(axis=1)
    val_correct = (val_pred == y_val).astype(float)
    tau, val_cov, val_acc = choose_abstention_threshold_coverage(val_conf, val_correct, ABSTENTION_TARGET_COVERAGE)
    print("Threshold tau=%.6f  val_coverage=%.4f  val_acc_at_tau=%.4f" % (tau, val_cov, val_acc))

    # --- Apply to test set ---
    print("Loading test images from", TEST_CSV)
    X_test, y_test, tskipped, tn_total = load_images_from_csv(TEST_CSV)
    print("Test images loaded: %d (skipped=%d, csv_rows=%d)" % (len(X_test), tskipped, tn_total))

    print("Predicting on test set...")
    probs_test_raw = model.predict(X_test, batch_size=256, verbose=0)
    logits_test = to_logits(probs_test_raw)
    probs_test_cal = softmax_rows(logits_test / T)

    test_conf = probs_test_cal.max(axis=1)
    test_pred = probs_test_cal.argmax(axis=1)
    accepted = test_conf >= tau
    coverage_on_test = float(accepted.mean()) if len(accepted) else 0.0
    if accepted.sum() > 0:
        accuracy_on_test_at_threshold = float((test_pred[accepted] == y_test[accepted]).mean())
    else:
        accuracy_on_test_at_threshold = None
    n_test = int(len(y_test))

    result = {
        "temperature": float(T),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "abstention_threshold": float(tau),
        "coverage_on_test": coverage_on_test,
        "accuracy_on_test_at_threshold": accuracy_on_test_at_threshold,
        "n_test": n_test,
        # extra transparency fields
        "n_val": int(len(y_val)),
        "n_train": int(len(train_idx)),
        "seed": int(SEED),
        "val_fraction": float(VAL_FRACTION),
        "ece_n_bins": int(ECE_BINS),
        "abstention_target_coverage": float(ABSTENTION_TARGET_COVERAGE),
        "val_coverage_at_threshold": float(val_cov),
        "val_accuracy_at_threshold": float(val_acc),
        "test_skipped_unreadable": int(tskipped),
        "temp_search_iters": int(iters),
        "fit_method": "golden-section on T in [%.2f, %.2f]" % (TEMP_LO, TEMP_HI),
        "split_method": "stratified per-class seeded shuffle (numpy; not sklearn)",
        "logit_recovery": "log(clip(p,1e-12,1)) from softmax output",
        "calibrated_at": datetime.datetime.now().isoformat(),
        "model_path": os.path.relpath(MODEL_PATH, ROOT),
        "caveat": "Val split derived from training data; test set held-out status unproven (B3: 8 byte-identical train/test duplicates).",
    }

    out_path = os.path.join(RESULTS, "calibration.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=_json_safe)
    print("Saved:", out_path)
    print(json.dumps(result, indent=2, default=_json_safe))


if __name__ == "__main__":
    main()
