"""M1 — Eval core for the Trust Lab traffic-sign app.

Loads the trained model, smoke-tests prediction on 10 images, runs the full
evaluation on the GTSRB test set, and writes ``results/eval_metrics.json``
(held-out accuracy as a 0-1 float plus n).

With ``--leakage-check`` it also runs a train-vs-test leakage analysis and
writes ``results/leakage_report.json``.

Paths are resolved relative to this file so the script runs from any cwd.
"""

import os
import sys
import json
import argparse
import hashlib
import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

import predict  # noqa: E402  (imported after chdir so its cwd-relative MODEL_PATH resolves)

MODEL_PATH = os.path.join(ROOT, "model", "traffic_sign_model.keras")
DATASET = os.path.join(ROOT, "dataset")
RESULTS = os.path.join(ROOT, "results")
IMG_SIZE = 32


def _json_safe(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (set,)):
        return sorted(obj)
    raise TypeError("not serializable: %r" % (type(obj),))


def load_model_once():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found: " + MODEL_PATH)
    return load_model(MODEL_PATH)


def smoke_test(model, n=10):
    """Run predict.predict_file on n images; return a small report dict."""
    report = {"n_requested": n, "n_ok": 0, "errors": [], "samples": []}
    test_csv = os.path.join(DATASET, "Test.csv")
    table = pd.read_csv(test_csv)
    rows = table.head(n)
    for _, r in rows.iterrows():
        path = os.path.join(DATASET, str(r["Path"]))
        try:
            class_id, sign_name, confidence, status = predict.predict_file(path)
            report["n_ok"] += 1
            if len(report["samples"]) < n:
                report["samples"].append({
                    "path": str(r["Path"]),
                    "true_class": int(r["ClassId"]),
                    "pred_class": int(class_id),
                    "confidence": float(confidence),
                    "status": str(status),
                })
        except Exception as e:  # noqa: BLE001
            if len(report["errors"]) < 5:
                report["errors"].append({"path": str(r["Path"]), "error": str(e)})
    report["passed"] = report["n_ok"] == n
    return report


def evaluate(model):
    table = pd.read_csv(os.path.join(DATASET, "Test.csv"))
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
    y_true = np.array(labels)
    probs = model.predict(X, batch_size=256, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    correct = int(np.sum(y_pred == y_true))
    accuracy = float(correct / len(y_true)) if len(y_true) else 0.0

    return {
        "accuracy": accuracy,
        "n": int(len(y_true)),
        "n_skipped_unreadable": int(skipped),
        "n_correct": correct,
        "n_classes": int(len(np.unique(y_true))),
    }


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_md5(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return hashlib.md5(img.tobytes()).hexdigest()


def leakage_check():
    train_csv = os.path.join(DATASET, "Train.csv")
    test_csv = os.path.join(DATASET, "Test.csv")
    train_table = pd.read_csv(train_csv)
    test_table = pd.read_csv(test_csv)

    # Train image hashes
    train_file_hashes = {}
    train_content_hashes = {}
    train_basenames = set()
    train_paths = set()
    train_unreadable = 0
    for _, r in train_table.iterrows():
        p = os.path.join(DATASET, str(r["Path"]))
        train_basenames.add(os.path.basename(str(r["Path"])))
        train_paths.add(str(r["Path"]))
        if not os.path.exists(p):
            continue
        fh = _file_md5(p)
        train_file_hashes.setdefault(fh, str(r["Path"]))
        ch = _content_md5(p)
        if ch is not None:
            train_content_hashes.setdefault(ch, str(r["Path"]))
        else:
            train_unreadable += 1

    # Test image hashes
    test_file_dup_pairs = []
    test_content_dup_pairs = []
    test_internal_file_dups = 0
    seen_test_file = set()
    test_basenames = set()
    test_paths = set()
    test_unreadable = 0
    n_test = 0
    exact_file_dup_count = 0
    exact_content_dup_count = 0
    filename_overlap_count = 0
    path_overlap_count = 0

    test_class_counts = {}
    train_class_counts = {}

    for _, r in train_table.iterrows():
        train_class_counts[int(r["ClassId"])] = train_class_counts.get(int(r["ClassId"]), 0) + 1

    for _, r in test_table.iterrows():
        n_test += 1
        tp = str(r["Path"])
        test_paths.add(tp)
        bn = os.path.basename(tp)
        test_basenames.add(bn)
        if bn in train_basenames:
            filename_overlap_count += 1
        if tp in train_paths:
            path_overlap_count += 1
        test_class_counts[int(r["ClassId"])] = test_class_counts.get(int(r["ClassId"]), 0) + 1

        p = os.path.join(DATASET, tp)
        if not os.path.exists(p):
            continue
        fh = _file_md5(p)
        if fh in seen_test_file:
            test_internal_file_dups += 1
        seen_test_file.add(fh)
        if fh in train_file_hashes and len(test_file_dup_pairs) < 20:
            test_file_dup_pairs.append({"test": tp, "train": train_file_hashes[fh]})
        if fh in train_file_hashes:
            exact_file_dup_count += 1

        ch = _content_md5(p)
        if ch is None:
            test_unreadable += 1
            continue
        if ch in train_content_hashes:
            exact_content_dup_count += 1
            if len(test_content_dup_pairs) < 20:
                test_content_dup_pairs.append({"test": tp, "train": train_content_hashes[ch]})

    # findings
    findings = []
    if exact_file_dup_count == 0:
        findings.append("No test image is byte-identical to a train image (exact file-hash duplicates: 0).")
    else:
        findings.append("LEAKAGE RISK: %d of %d test images are byte-identical to train images." % (exact_file_dup_count, n_test))
    if exact_content_dup_count == 0:
        findings.append("No test image matches a train image after resize to 32x32 RGB (content-hash duplicates: 0).")
    else:
        findings.append("LEAKAGE RISK: %d of %d test images match a train image at 32x32 (content-hash duplicates)." % (exact_content_dup_count, n_test))
    if filename_overlap_count == 0:
        findings.append("No filename overlap between train and test sets.")
    else:
        findings.append("Filename overlap between train and test: %d." % filename_overlap_count)
    if path_overlap_count == 0:
        findings.append("No identical relative paths between train and test sets.")
    else:
        findings.append("Identical relative paths between train and test: %d." % path_overlap_count)
    if test_internal_file_dups == 0:
        findings.append("No duplicate images within the test set (file-hash).")
    else:
        findings.append("Test set contains %d internal duplicate images (file-hash)." % test_internal_file_dups)

    tc = list(train_class_counts.values())
    ec = list(test_class_counts.values())
    findings.append("Train class counts: min=%d max=%d total=%d." % (min(tc), max(tc), sum(tc)))
    findings.append("Test class counts: min=%d max=%d total=%d." % (min(ec), max(ec), sum(ec)))
    findings.append(
        "Hashing only detects exact/near-exact duplicates. It cannot rule out temporal "
        "leakage (same recording/track across splits) or augmented variants. Held-out "
        "status of the test set is therefore NOT proven by this check alone."
    )

    report = {
        "checked_at": datetime.datetime.now().isoformat(),
        "n_train": int(len(train_table)),
        "n_train_images_hashed": int(len(train_file_hashes)),
        "n_test": int(n_test),
        "train_unreadable": int(train_unreadable),
        "test_unreadable": int(test_unreadable),
        "exact_file_duplicate_count": int(exact_file_dup_count),
        "exact_content_duplicate_count": int(exact_content_dup_count),
        "filename_overlap_count": int(filename_overlap_count),
        "path_overlap_count": int(path_overlap_count),
        "test_internal_duplicate_count": int(test_internal_file_dups),
        "exact_file_duplicate_pairs_sample": test_file_dup_pairs,
        "exact_content_duplicate_pairs_sample": test_content_dup_pairs,
        "train_class_counts": {str(k): int(v) for k, v in sorted(train_class_counts.items())},
        "test_class_counts": {str(k): int(v) for k, v in sorted(test_class_counts.items())},
        "findings": findings,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="M1 eval core")
    parser.add_argument("--leakage-check", action="store_true",
                        help="Also run train-vs-test leakage analysis.")
    args = parser.parse_args()

    os.makedirs(RESULTS, exist_ok=True)

    print("Loading model:", MODEL_PATH)
    model = load_model_once()
    print("Model loaded. input=%s output=%s" % (model.input_shape, model.output_shape))

    print("Smoke test: predict on 10 images...")
    st = smoke_test(model, 10)
    print("Smoke test: %d/%d ok, passed=%s" % (st["n_ok"], st["n_requested"], st["passed"]))
    if st["errors"]:
        for e in st["errors"]:
            print("  ERR", e)

    print("Evaluating on test set...")
    ev = evaluate(model)
    print("Accuracy: %.6f  n=%d  correct=%d  skipped=%d" % (
        ev["accuracy"], ev["n"], ev["n_correct"], ev["n_skipped_unreadable"]))

    metrics = {
        "accuracy": ev["accuracy"],
        "n": ev["n"],
        "n_correct": ev["n_correct"],
        "n_skipped_unreadable": ev["n_skipped_unreadable"],
        "n_classes": ev["n_classes"],
        "model_path": os.path.relpath(MODEL_PATH, ROOT),
        "dataset": os.path.relpath(DATASET, ROOT),
        "smoke_test": st,
        "evaluated_at": datetime.datetime.now().isoformat(),
    }
    metrics_path = os.path.join(RESULTS, "eval_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_json_safe)
    print("Saved:", metrics_path)

    if args.leakage_check:
        print("Running leakage check (this may take a while)...")
        rep = leakage_check()
        rep_path = os.path.join(RESULTS, "leakage_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=_json_safe)
        print("Saved:", rep_path)
        print("--- findings ---")
        for finding in rep["findings"]:
            print(" -", finding)


if __name__ == "__main__":
    main()
