import streamlit as st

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

with col_right:
    st.subheader("At a glance")
    st.metric("Classes recognised", "43")
    st.metric("Test accuracy", "95.76 %")
    st.metric("Macro F1 score", "0.940")

st.divider()

st.warning(
    "**Limitation:** High confidence does not guarantee correctness. "
    "The model was trained on real GTSRB photos and may struggle with clean computer icons."
)
