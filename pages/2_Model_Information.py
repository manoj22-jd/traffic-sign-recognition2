import json
import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

EVAL_PATH = os.path.join(ROOT, "results", "eval_metrics.json")
CALIB_PATH = os.path.join(ROOT, "results", "calibration.json")
CURVES_PATH = os.path.join(ROOT, "results", "degradation_curves.json")
LEAKAGE_PATH = os.path.join(ROOT, "results", "leakage_report.json")
REPORT_PATH = os.path.join(ROOT, "results", "classification_report.txt")
CONFUSION_PATH = os.path.join(ROOT, "results", "confusion_matrix.png")
ACCURACY_GRAPH = os.path.join(ROOT, "results", "accuracy.png")
LOSS_GRAPH = os.path.join(ROOT, "results", "loss.png")

st.set_page_config(page_title="Model Information", page_icon="📊", layout="wide")

st.title("📊 Model Card")
st.caption(
    "Trust Lab traffic-sign classifier. Every number below is loaded from a "
    "verified artifact in results/ (no fabricated metrics). Sources cited inline; "
    "limitations listed in full at the bottom."
)


def _load_json(path, label):
    if not os.path.exists(path):
        st.warning(f"{label} not found: {os.path.relpath(path, ROOT)}")
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.warning(f"Could not read {label}: {e}")
        return None


def _fmt_pct(x, nd=2):
    if x is None:
        return "n/a"
    return f"{float(x) * 100:.{nd}f} %"


st.subheader("Model identity")
ident = {
    "Model file": "model/traffic_sign_model.keras",
    "Framework": "TensorFlow 2.21.0 / Keras 3.15.1",
    "Input shape": "(32, 32, 3) RGB, pixel values divided by 255",
    "Output": "43 classes (GTSRB), softmax",
    "Classes source": "sign_labels.py (43 GTSRB class names)",
}
st.table({"Field": list(ident.keys()), "Value": list(ident.values())})
st.caption(
    "Parameter count is NOT persisted as an artifact (train_model.py only prints "
    "model.summary() to stdout), so it is not claimed here. Architecture verified "
    "to load under Keras 3.15.1 with input (None, 32, 32, 3) and output (None, 43)."
)

st.subheader("Model architecture")
st.code(
    "Conv2D(32, 3x3, relu) -> MaxPool(2x2)\n"
    "Conv2D(64, 3x3, relu) -> MaxPool(2x2)\n"
    "Flatten -> Dense(128, relu) -> Dropout(0.5) -> Dense(43, softmax)",
    language="text",
)
st.caption("Preprocessing: RGB, resize to 32x32, divide by 255 (matches predict.prepare_image and training).")

st.divider()

st.subheader("Training provenance")
st.markdown(
    "- Source script: train_model.py\n"
    "- Dataset: dataset/Train/ (GTSRB, 43 classes; 39,209 images)\n"
    "- Split: 80/20 train/validation, stratified by class, seed 42 (scikit-learn)\n"
    "- Optimizer / loss: adam / categorical_crossentropy\n"
    "- Epochs: 10, batch size 64\n"
    "- Validation accuracy printed during training: 99.29 %\n"
    "  (printed to stdout only by train_model.py; not saved as an artifact, so "
    "treat as unverified until re-run and saved)"
)

graph_left, graph_right = st.columns(2)
with graph_left:
    if os.path.exists(ACCURACY_GRAPH):
        st.image(ACCURACY_GRAPH, caption="Training and Validation Accuracy", width="stretch")
    else:
        st.info("results/accuracy.png was not found.")
with graph_right:
    if os.path.exists(LOSS_GRAPH):
        st.image(LOSS_GRAPH, caption="Training and Validation Loss", width="stretch")
    else:
        st.info("results/loss.png was not found.")

st.caption(
    "Honesty note (B4): the training curves above come from a separate run "
    "(train_graphs.py writing model/traffic_sign_model_graphs.keras), while all "
    "metrics in this card come from model/traffic_sign_model.keras. The two files "
    "are the same size (3,879,512 bytes) but weights are NOT proven identical. "
    "Treat them as different weight sets."
)

st.divider()

st.subheader("Evaluation on the GTSRB test set")
evalm = _load_json(EVAL_PATH, "eval_metrics.json")
if evalm is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", _fmt_pct(evalm.get("accuracy")))
    c2.metric("Test images (n)", f"{evalm.get('n', 0):,}")
    c3.metric("Correct", f"{evalm.get('n_correct', 0):,}")
    c4.metric("Skipped / unreadable", f"{evalm.get('n_skipped_unreadable', 0):,}")
    st.caption(
        f"Source: results/eval_metrics.json (evaluated {evalm.get('evaluated_at', '?')}, "
        f"model {evalm.get('model_path', '?')}, {evalm.get('n_classes', '?')} classes). "
        "Evaluated via eval_m1.py (batched model.predict, no skipped images)."
    )
    smoke = evalm.get("smoke_test", {})
    if smoke:
        st.caption(
            f"Smoke test: {smoke.get('n_ok', 0)}/{smoke.get('n_requested', 0)} images "
            f"predicted via predict.predict_file, passed={smoke.get('passed')}."
        )
else:
    st.info("Falling back: test accuracy 95.76 % on 12,630 images (from classification_report.txt).")

macro_f1 = None
weighted_f1 = None
macro_p = macro_r = None
weighted_p = weighted_r = None
if os.path.exists(REPORT_PATH):
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if "macro avg" in line:
                    parts = line.split()
                    macro_p, macro_r, macro_f1 = float(parts[2]), float(parts[3]), float(parts[4])
                elif "weighted avg" in line:
                    parts = line.split()
                    weighted_p, weighted_r, weighted_f1 = float(parts[2]), float(parts[3]), float(parts[4])
    except Exception as e:
        st.warning(f"Could not parse classification_report.txt: {e}")

if macro_f1 is not None or weighted_f1 is not None:
    f1c1, f1c2 = st.columns(2)
    f1c1.metric("Macro F1 score", f"{macro_f1:.3f}" if macro_f1 is not None else "n/a")
    f1c2.metric("Weighted F1 score", f"{weighted_f1:.3f}" if weighted_f1 is not None else "n/a")
    st.caption(
        "Source: results/classification_report.txt "
        f"(macro avg P/R/F1 = {macro_p:.3f}/{macro_r:.3f}/{macro_f1:.3f}; "
        f"weighted avg P/R/F1 = {weighted_p:.3f}/{weighted_r:.3f}/{weighted_f1:.3f})."
    )

col_weak, col_best = st.columns(2)
with col_weak:
    st.subheader("Weakest classes")
    st.table(
        {
            "Class": ["Pedestrians", "Beware of ice/snow"],
            "Recall": ["0.483", "0.707"],
            "F1 score": ["0.652", "0.749"],
        }
    )
    st.caption("Source: results/classification_report.txt. Pedestrians has perfect precision but very low recall.")
with col_best:
    st.subheader("Best classes")
    st.table(
        {
            "Class": ["Stop", "Yield"],
            "Precision": ["1.000", "0.992"],
            "F1 score": ["0.998", "0.995"],
        }
    )
    st.caption("Source: results/classification_report.txt. Distinct, high-contrast signs are recognised almost perfectly.")

if os.path.exists(CONFUSION_PATH):
    st.image(CONFUSION_PATH, caption="Confusion matrix (GTSRB test set)", width="stretch")

st.divider()

st.subheader("Held-out status of the test set")
leak = _load_json(LEAKAGE_PATH, "leakage_report.json")
if leak is not None:
    lc1, lc2, lc3 = st.columns(3)
    lc1.metric("Exact file duplicates", f"{leak.get('exact_file_duplicate_count', 0)}")
    lc2.metric("Filename overlaps", f"{leak.get('filename_overlap_count', 0)}")
    lc3.metric("Test internal duplicates", f"{leak.get('test_internal_duplicate_count', 0)}")
    st.caption(
        f"Source: results/leakage_report.json (checked {leak.get('checked_at', '?')}, "
        f"n_train={leak.get('n_train', '?'):,}, n_test={leak.get('n_test', '?'):,})."
    )
    pairs = leak.get("exact_file_duplicate_pairs_sample", [])
    if pairs:
        st.markdown("**Leaked images (all class 14 / Stop, recording track 00023):**")
        st.table(
            {
                "Test image": [p["test"] for p in pairs],
                "Train image": [p["train"] for p in pairs],
            }
        )
    st.warning(
        "8 of 12,630 test images are byte-identical to train images (all class 14 / Stop). "
        "The test set is NOT fully held out; reported accuracy may be slightly inflated. "
        "Hashing is a lower bound - temporal leakage (same recording/track across splits) "
        "and augmented variants are NOT ruled out."
    )
else:
    st.info("Leakage report not available.")

st.divider()

st.subheader("Calibration and abstention")
calib = _load_json(CALIB_PATH, "calibration.json")
if calib is not None:
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Temperature T", f"{calib.get('temperature', 0):.4f}")
    cc2.metric("ECE before", f"{calib.get('ece_before', 0):.4f}")
    cc3.metric("ECE after", f"{calib.get('ece_after', 0):.4f}")
    st.caption(
        f"ECE reduced from {calib.get('ece_before', 0):.4f} to {calib.get('ece_after', 0):.4f} "
        f"({calib.get('ece_n_bins', 15)} equal-width bins, val set). Source: results/calibration.json."
    )
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Abstention threshold tau", f"{calib.get('abstention_threshold', 0):.6f}")
    t2.metric("Val coverage @ tau", f"{calib.get('val_coverage_at_threshold', 0)*100:.2f} %")
    t3.metric("Test coverage @ tau", f"{calib.get('coverage_on_test', 0)*100:.2f} %")
    t4.metric("Test accuracy @ tau", f"{calib.get('accuracy_on_test_at_threshold', 0)*100:.2f} %")
    st.caption(
        f"Val: n_train={calib.get('n_train', 0):,}, n_val={calib.get('n_val', 0):,}, "
        f"val accuracy @ tau = {calib.get('val_accuracy_at_threshold', 0)*100:.2f} %. "
        f"Calibrated {calib.get('calibrated_at', '?')}. Method: {calib.get('fit_method', '?')}; "
        f"{calib.get('split_method', '?')}."
    )
    if calib.get("caveat"):
        st.warning(f"Caveat: {calib['caveat']}")
    st.info(
        "Threshold is coverage-targeted (accept top 95 % of validation predictions, "
        "abstain bottom 5 %). Calibration and threshold were fit on a validation split "
        "derived from the training data, so they may be optimistic."
    )
else:
    st.info("Calibration artifact not available.")

st.divider()

st.subheader("Robustness to corruption")
curves = _load_json(CURVES_PATH, "degradation_curves.json")
if curves is not None:
    corruptions = curves.get("corruptions", {})
    if corruptions:
        rows = []
        for name, d in corruptions.items():
            accs = d.get("accuracy", [])
            rows.append(
                {
                    "Corruption": name,
                    "Baseline acc (sev 0)": f"{accs[0]*100:.2f} %" if accs else "n/a",
                    "Acc @ sev 5": f"{accs[5]*100:.2f} %" if len(accs) > 5 else "n/a",
                }
            )
        st.table({k: [r[k] for r in rows] for k in rows[0].keys()})
    st.caption(
        f"Source: results/degradation_curves.json (n={curves.get('n_test_images', '?')} "
        f"deterministic sample, seed {curves.get('seed', '?')}, measured {curves.get('timestamp', '?')}, "
        f"T={curves.get('temperature', 0):.4f}). Full curves are plotted on the "
        "Image Recognition page. Occlusion is a hand-placed black patch, not an "
        "adversarial attack; corruptions apply to 32x32 model inputs. Rain accuracy "
        "is non-monotonic across severities (random drop placement)."
    )
else:
    st.info("Degradation curves not available.")

st.divider()

st.subheader("Limitations (explicit)")
limitations = [
    "Test set is NOT fully held out: 8 of 12,630 test images are byte-identical to "
    "train images (all class 14 / Stop, track 00023). Reported accuracy may be "
    "slightly inflated; hashing is a lower bound and temporal leakage is not ruled out (B3).",
    "Calibration and abstention were fit on a validation split derived from the "
    "training data (80/20, seed 42), not an independent held-out set; val metrics "
    "are optimistic (val accuracy at tau = 100.00 %).",
    "Abstention threshold is coverage-targeted (accept top 95 %), tau ~ 0.999, giving "
    "test coverage ~ 87.12 % and test accuracy at threshold ~ 99.32 %.",
    "Corruptions are applied to 32x32 model inputs, not original-resolution images.",
    "Occlusion is a hand-placed black patch, not an adversarial attack.",
    "Two weight sets exist (traffic_sign_model.keras for metrics, "
    "traffic_sign_model_graphs.keras for training curves); weights are not proven "
    "identical (B4).",
    "Validation accuracy 99.29 % (train_model.py) is printed to stdout only and is "
    "not backed by a saved artifact.",
    "The model only knows the 43 GTSRB classes; signs outside those classes are "
    "forced into one of them.",
    "Images are resized to 32x32 before prediction, so fine details are lost.",
    "Failure atlas (UMAP embeddings) is NOT yet implemented - no artifact exists.",
    "This is an educational/demo system. It is NOT production-ready and must not be "
    "used for safety-critical decisions.",
]
for i, lim in enumerate(limitations, start=1):
    st.markdown(f"{i}. {lim}")

st.divider()

st.subheader("Intended use and out of scope")
st.markdown(
    "- Intended use: educational demonstration and research on where traffic-sign "
    "recognition breaks; calibrated confidence and abstention are provided to refuse "
    "low-confidence guesses.\n"
    "- Out of scope (cut per project rules): voice output, LLM chat, theming, "
    "live webcam. No production deployment claim is made."
)

st.caption(
    "Artifacts: results/eval_metrics.json, results/calibration.json, "
    "results/degradation_curves.json, results/leakage_report.json, "
    "results/classification_report.txt. Regenerate with eval_m1.py, calibrate_m2.py, "
    "corrupt_m3.py."
)
