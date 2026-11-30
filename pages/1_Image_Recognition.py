import os
import sys

import numpy as np
import streamlit as st
from PIL import Image

# Make sure the project root is importable when this page runs from the pages/ folder.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from predict import predict_image, CONFIDENCE_THRESHOLD  # noqa: E402

st.set_page_config(page_title="Image Recognition", page_icon="🚦", layout="wide")

st.title("🖼️ Image Recognition")
st.write("Upload a traffic sign image. A CNN trained on the GTSRB dataset will predict the sign.")

uploaded = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
        st.stop()

    st.image(image, caption="Uploaded image", width=250)

    try:
        class_id, name, confidence, status = predict_image(np.array(image))
    except Exception as error:
        st.error("Prediction failed: " + str(error))
        st.stop()

    st.subheader("Result")
    if status == "Recognised":
        st.success("Predicted sign: " + name)
    else:
        st.warning("Low confidence. The model is not sure, so no sign name is shown.")

    st.write("Confidence: " + str(round(confidence * 100, 1)) + " %")
    st.progress(min(max(confidence, 0.0), 1.0))
    st.write("Status: " + status)
    st.caption(
        "Confidence threshold: " + str(int(CONFIDENCE_THRESHOLD * 100)) + " %. "
        "A high confidence does not guarantee a correct prediction."
    )
