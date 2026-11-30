import streamlit as st
import os
import sys
import tempfile

# Ensure the root folder is in the path so predict.py works
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from predict import predict_file

st.title("🖼️ Image Recognition")

st.markdown("""
Upload a photo of a traffic sign, or try the samples below to see how the model performs on different types of images.
""")

# --- SAMPLE IMAGES SECTION ---
st.subheader("Try a sample image")

# 1. Meta folder (Clean icons)
meta_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'Meta'))
meta_files = []
if os.path.exists(meta_dir):
    meta_files = [f for f in os.listdir(meta_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

# 2. Assets folder (Real Test photos)
assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'assets'))
asset_files = []
if os.path.exists(assets_dir):
    asset_files = [f for f in os.listdir(assets_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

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
        st.warning("Assets folder not found on server. Please add images to the 'assets' folder.")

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
        st.image(image_to_process, caption="Selected Image", width=300)
        
        with st.spinner("Analyzing image..."):
            if is_uploaded_file:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                    tmp_file.write(image_to_process.getvalue())
                    tmp_path = tmp_file.name
                class_id, sign_name, confidence, status = predict_file(tmp_path)
                os.remove(tmp_path)
            else:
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
            
            st.info("Note: High confidence does not guarantee correctness. The model was trained on real GTSRB photos and may struggle with clean computer icons (like the Meta folder).")
            
    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")