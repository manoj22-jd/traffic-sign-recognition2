import json
import os
import re
import streamlit as st


def _load_metrics():
    """Load accuracy, n, n_correct, evaluated_at from eval_metrics.json,
    and macro F1 from classification_report.txt. Returns (metrics_dict, fallbacks_used).
    """
    root = os.path.dirname(os.path.abspath(__file__))
    metrics = {
        "accuracy": None,
        "n": None,
        "n_correct": None,
        "evaluated_at": None,
        "macro_f1": None,
    }
    fallbacks = []

    # --- eval_metrics.json ---
    try:
        path = os.path.join(root, "results", "eval_metrics.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("accuracy"), (int, float)):
            metrics["accuracy"] = float(data["accuracy"])
        if isinstance(data.get("n"), int):
            metrics["n"] = int(data["n"])
        if isinstance(data.get("n_correct"), int):
            metrics["n_correct"] = int(data["n_correct"])
        if isinstance(data.get("evaluated_at"), str):
            metrics["evaluated_at"] = data["evaluated_at"]
    except Exception:
        fallbacks.append("eval_metrics.json")

    # --- classification_report.txt (macro avg F1) ---
    try:
        path = os.path.join(root, "results", "classification_report.txt")
        text = open(path, "r", encoding="utf-8").read()
        for line in text.splitlines():
            if line.strip().startswith("macro avg"):
                parts = line.split()
                # format: 'macro avg  <precision>  <recall>  <f1>  <support>'
                f1_str = parts[-2]
                metrics["macro_f1"] = float(f1_str)
                break
    except Exception:
        fallbacks.append("classification_report.txt")

    return metrics, fallbacks


st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide",
)

st.sidebar.success("✅ Select a page above to get started.")

st.title("🚦 Traffic Sign Recognition System")
st.caption("VTU 5th Semester CSE Mini Project — Deep Learning")

st.write(
    "This application uses a Convolutional Neural Network (CNN) trained on the "
    "**German Traffic Sign Recognition Benchmark (GTSRB)** dataset to recognise "
    "43 different traffic signs. Upload a photo of a traffic sign and the model "
    "will predict which sign it is, together with a confidence score."
)

st.divider()

col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("How to use this app")
    st.markdown(
        "1. Open **Image Recognition** from the sidebar.\n"
        "2. Upload a traffic sign photo (JPG or PNG).\n"
        "3. The model resizes the image to 32×32, normalises it, and predicts the sign.\n"
        "4. If the confidence is below 80 %, the app reports the result as "
        "*Low confidence* instead of naming the sign."
    )
    st.markdown(
        "Use the **Model Information** page to see the evaluation metrics and the "
        "training graphs, and the **About Team** page for project credits."
    )

metrics, fallbacks = _load_metrics()

with col_right:
    st.subheader("At a glance")
    st.metric("Classes recognised", "43")
    if fallbacks:
        missed = ", ".join(fallbacks)
        st.warning(
            f"Metrics are falling back to hardcoded values because the following "
            f"result file(s) could not be read: {missed}. "
            "Run the evaluation scripts and refresh to see live numbers."
        )

    # --- Test accuracy ---
    if metrics["accuracy"] is not None:
        acc_pct = metrics["accuracy"] * 100
        acc_str = f"{acc_pct:.2f} %"
    else:
        acc_str = "95.76 %"

    # --- Macro F1 ---
    if metrics["macro_f1"] is not None:
        f1_str = f"{metrics['macro_f1']:.3f}"
    else:
        f1_str = "0.940"

    st.metric("Test accuracy", acc_str)
    st.metric("Macro F1 score", f1_str)

    # --- Sample size and correct count ---
    if metrics["n"] is not None:
        st.metric("Test images (n)", f"{metrics['n']:,}")
    else:
        st.metric("Test images (n)", "12,630")

    if metrics["n_correct"] is not None:
        st.metric("Correct predictions", f"{metrics['n_correct']:,}")
    else:
        st.metric("Correct predictions", "12,095")

    # --- Evaluation timestamp ---
    if metrics["evaluated_at"] is not None:
        st.caption(f"Evaluated at: {metrics['evaluated_at']}")
    else:
        st.caption("Evaluated at: (not available)")

st.divider()

st.warning(
    "**Limitation:** High confidence does not guarantee correctness. "
    "The model was trained on real GTSRB photos and may struggle with clean computer icons."
)
