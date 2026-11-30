import os
import sys

import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.set_page_config(page_title="Model Information", page_icon="📊", layout="wide")

st.title("📊 Model Information")

st.subheader("Model architecture")
st.code(
    "Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten\n"
    "-> Dense(128) -> Dropout(0.5) -> Dense(43, softmax)",
    language="text",
)
st.caption("Input: 32×32 RGB, pixel values divided by 255.")

st.divider()

st.subheader("Evaluation on the GTSRB test set")
col1, col2, col3 = st.columns(3)
col1.metric("Test accuracy", "95.76 %")
col2.metric("Macro F1 score", "0.940")
col3.metric("Weighted F1 score", "0.957")
st.caption("Measured on 12,630 test images.")

st.divider()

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
    st.caption(
        "Pedestrians has perfect precision but very low recall — the model often "
        "misses these signs rather than mislabelling other signs as this one."
    )

with col_best:
    st.subheader("Best classes")
    st.table(
        {
            "Class": ["Stop", "Yield"],
            "Precision": ["1.000", "0.992"],
            "F1 score": ["0.998", "0.995"],
        }
    )
    st.caption("Distinct, high-contrast signs are recognised almost perfectly.")

st.divider()

st.subheader("Training graphs")

accuracy_path = os.path.join(ROOT_DIR, "results", "accuracy.png")
loss_path = os.path.join(ROOT_DIR, "results", "loss.png")

graph_left, graph_right = st.columns(2)

with graph_left:
    if os.path.exists(accuracy_path):
        st.image(accuracy_path, caption="Training and Validation Accuracy", width="stretch")
    else:
        st.info("results/accuracy.png was not found.")

with graph_right:
    if os.path.exists(loss_path):
        st.image(loss_path, caption="Training and Validation Loss", width="stretch")
    else:
        st.info("results/loss.png was not found.")
