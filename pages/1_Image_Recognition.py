import streamlit as st
import os
import sys
import tempfile

# Ensure the root folder is in the path so predict.py works
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from predict import predict_file

st.title("🖼️ Image Recognition")

st.markdown("""
Upload a photo of a traffic sign, or use one of our sample images below to test the model.
""")

# --- SAMPLE IMAGES SECTION ---
st.subheader("Try a sample image")
col1, col2 = st.columns(2)

assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'assets'))
roadwork_path = os.path.join(assets_dir, 'roadwork.png')
stop_path = os.path.join(assets_dir, 'stop.png')

sample_choice = None

with col1:
    if os.path.exists(roadwork_path):
        if st.button("Load Road Work Sample"):
            sample_choice = roadwork_path
    else:
        st.warning("Road work sample missing.")

with col2:
    if os.path.exists(stop_path):
        if st.button("Load Stop Sample"):
            sample_choice = stop_path
    else:
        st.warning("Stop sample missing.")

st.divider()

# --- UPLOAD SECTION ---
st.subheader("Or upload your own image")
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

# Determine which image to process
image_to_process = None
is_uploaded_file = False

if uploaded_file is not None:
    image_to_process = uploaded_file
    is_uploaded_file = True
elif sample_choice is not None:
    image_to_process = sample_choice
    is_uploaded_file = False

# --- PREDICTION SECTION ---
if image_to_process is not None:
    try:
        # Display the image
        st.image(image_to_process, caption="Selected Image", width=300)
        
        with st.spinner("Analyzing image..."):
            if is_uploaded_file:
                # Save uploaded file to temp
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                    tmp_file.write(image_to_process.getvalue())
                    tmp_path = tmp_file.name
                class_id, sign_name, confidence, status = predict_file(tmp_path)
                os.remove(tmp_path)
            else:
                # It's a local sample path
                class_id, sign_name, confidence, status = predict_file(image_to_process)
            
            # Display Results
            st.subheader("Result")
            if confidence >= 0.80:
                st.success(f"**Predicted sign:** {sign_name}")
            else:
                st.warning(f"**Predicted sign:** {sign_name} (Low Confidence)")
                
            st.write(f"**Confidence:** {confidence * 100:.2f}%")
            st.progress(float(confidence))
            st.caption(f"Status: {status} | Class ID: {class_id}")
            
            st.info("Note: High confidence does not guarantee correctness. The model was trained on real GTSRB photos and may struggle with clean computer icons.")
            
    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")