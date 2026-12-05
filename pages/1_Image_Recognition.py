import json
import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st

# Resolve project root so model/results paths work regardless of cwd.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from predict import SIGN_LABELS, get_model, prepare_image

CALIB_PATH = os.path.join(ROOT, "results", "calibration.json")
CURVES_PATH = os.path.join(ROOT, "results", "degradation_curves.json")

# Fallbacks (used only if the artifact files are missing, with a visible warning).
FALLBACK_T = 0.48840119072906724
FALLBACK_TAU = 0.9990183115005493

st.title("Image Recognition - Trust Lab")

st.markdown(
    "Upload a photo of a traffic sign, or try a sample, to see the model's "
    "prediction with **calibrated** confidence and an ACCEPT/ABSTAIN decision. "
    "Confidence is temperature-scaled (T from `results/calibration.json`); "
    "the badge uses an abstention threshold chosen on a validation split."
)

# --- Load calibration artifact ---
calib = None
if os.path.exists(CALIB_PATH):
    try:
        with open(CALIB_PATH, "r", encoding="utf-8") as f:
            calib = json.load(f)
    except Exception as e:
        st.warning(f"Could not read calibration.json: {e}")
else:
    st.warning("results/calibration.json not found; using fallback constants.")

if calib is not None:
    T = float(calib.get("temperature", FALLBACK_T))
    tau = float(calib.get("abstention_threshold", FALLBACK_TAU))
    calib_caveat = calib.get("caveat", "")
else:
    T = FALLBACK_T
    tau = FALLBACK_TAU
    calib_caveat = ""

# --- Load degradation curves artifact ---
curves = None
if os.path.exists(CURVES_PATH):
    try:
        with open(CURVES_PATH, "r", encoding="utf-8") as f:
            curves = json.load(f)
    except Exception as e:
        st.warning(f"Could not read degradation_curves.json: {e}")
else:
    st.warning("results/degradation_curves.json not found; degradation section disabled.")

# --- SAMPLE IMAGES SECTION ---
st.subheader("Try a sample image")

meta_dir = os.path.join(ROOT, "dataset", "Meta")
meta_files = []
if os.path.exists(meta_dir):
    meta_files = [f for f in os.listdir(meta_dir) if f.endswith((".png", ".jpg", ".jpeg"))]

assets_dir = os.path.join(ROOT, "assets")
asset_files = []
if os.path.exists(assets_dir):
    asset_files = [f for f in os.listdir(assets_dir) if f.endswith((".png", ".jpg", ".jpeg"))]

col1, col2 = st.columns(2)

sample_choice = None

with col1:
    st.markdown("**Clean Icons (Meta)**")
    if meta_files:
        selected_meta = st.selectbox("Select a Meta icon:", sorted(meta_files), key="meta_select")
        if st.button("Load Meta Icon"):
            sample_choice = os.path.join(meta_dir, selected_meta)
    else:
        st.warning("Meta folder not found on server.")

with col2:
    st.markdown("**Real Photos (Test)**")
    if asset_files:
        selected_asset = st.selectbox("Select a Test photo:", sorted(asset_files), key="asset_select")
        if st.button("Load Test Photo"):
            sample_choice = os.path.join(assets_dir, selected_asset)
    else:
        st.warning("Assets folder not found. Please add images to the 'assets' folder.")

st.divider()

# --- UPLOAD SECTION ---
st.subheader("Or upload your own image")
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

image_rgb = None
if uploaded_file is not None:
    buf = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is not None:
        image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
elif sample_choice is not None:
    bgr = cv2.imread(sample_choice)
    if bgr is not None:
        image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# --- PREDICTION SECTION ---
if image_rgb is not None:
    try:
        st.image(image_rgb, caption="Selected Image", width=300)

        with st.spinner("Analyzing image..."):
            model = get_model()
            probs_raw = model(prepare_image(image_rgb), training=False).numpy()[0]
            logits = np.log(np.clip(probs_raw, 1e-12, 1.0))
            calibrated = np.exp(logits / T - np.max(logits / T))
            calibrated = calibrated / calibrated.sum()

            order = np.argsort(calibrated)[::-1]
            top3 = order[:3]
            top1_id = int(top3[0])
            top1_conf = float(calibrated[top1_id])

        # Badge
        st.subheader("Decision")
        if top1_conf >= tau:
            st.success("ACCEPT")
        else:
            st.error("ABSTAIN: Model is not confident")

        # Top-3
        st.subheader("Top-3 predictions (calibrated)")
        for rank, idx in enumerate(top3, start=1):
            st.write(f"{rank}. {SIGN_LABELS[int(idx)]} - {calibrated[int(idx)] * 100:.2f}%")

        st.write(f"**Top-1 confidence (calibrated):** {top1_conf * 100:.2f}%")
        st.progress(float(top1_conf))
        st.caption(
            f"Class ID: {top1_id} | T = {T:.4f} | tau = {tau:.6f} | "
            f"top-1 raw prob = {float(probs_raw[top1_id]) * 100:.2f}%"
        )

        if calib_caveat:
            st.caption(f"Caveat: {calib_caveat}")

        st.info(
            "Note: High confidence does not guarantee correctness. The model was "
            "trained on real GTSRB photos and may struggle with clean computer "
            "icons (like the Meta folder). Calibration and the abstention "
            "threshold were fit on a validation split derived from the training "
            "data, so they may be optimistic."
        )

    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")

# --- DEGRADATION CURVES SECTION ---
st.divider()
st.subheader("Degradation Curves")

if curves is not None:
    corruptions = curves.get("corruptions", {})
    if corruptions:
        severities = list(range(6))
        chart_data = {"severity": severities}
        for name, d in corruptions.items():
            accs = d.get("accuracy", [])
            chart_data[name] = [float(accs[s]) if s < len(accs) else float("nan") for s in severities]

        try:
            import pandas as pd

            df = pd.DataFrame(chart_data)
            st.line_chart(df, x="severity")
        except Exception as e:
            st.error(f"Could not render chart: {e}")

        n_imgs = curves.get("n_test_images", "?")
        ts = curves.get("timestamp", "?")
        st.caption(
            f"Accuracy vs. severity for 6 corruptions on a deterministic sample of "
            f"n={n_imgs} test images. Measured {ts}. Temperature T={curves.get('temperature', T):.4f}."
        )
        caveat = curves.get("caveat", "")
        if caveat:
            st.caption(f"Caveat: {caveat}")
        st.caption(
            "Occlusion is a hand-placed black patch, not an adversarial attack. "
            "Corruptions are applied to 32x32 model inputs."
        )
    else:
        st.warning("No corruption series found in degradation_curves.json.")
else:
    st.warning("Degradation curves unavailable (missing or unreadable artifact).")
