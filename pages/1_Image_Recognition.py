import streamlit as st
import os
import sys
import tempfile
from PIL import Image

# Ensure the root folder is in the path so predict.py works
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from predict import predict_file

st.title("🖼️ Image Recognition")

st.markdown("""
Upload a photo of a traffic sign, or use one of our sample images below to test the model.
""")

# --- SAMPLE IMAGES SECTION ---
st.subheader("Try a sample image")

# We look for the dataset folder in the root directory
dataset_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'Train', '25')

if os.path.exists(dataset_dir):
    sample_files = [f for f in os.listdir(dataset_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.ppm'))]
    if sample_files:
        selected_sample = st.selectbox("Select a sample from the dataset:", sample_files)
        
        if st.button("Load Sample"):
            st.session_state['uploaded_image'] = os.path.join(dataset_dir, selected_sample)
            st.session_state['is_sample'] = True
else:
    st.warning("Sample dataset folder not found on the server.")

st.divider()

# --- UPLOAD SECTION ---
st.subheader("Or upload your own image")
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

# Clear sample image if user uploads a new one
if uploaded_file is not None:
    st.session_state['uploaded_image'] = uploaded_file
    st.session_state['is_sample'] = False

# --- PREDICTION SECTION ---
if 'uploaded_image' in st.session_state and st.session_state['uploaded_image'] is not None:
    image_data = st.session_state['uploaded_image']
    
    try:
        # Display the image
        st.image(image_data, caption="Selected Image", width=300)
        
        with st.spinner("Analyzing image..."):
            # If it's an uploaded file (BytesIO), save it to a temp file first
            if not st.session_state.get('is_sample', False):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                    tmp_file.write(image_data.getvalue())
                    tmp_path = tmp_file.name
                result = predict_file(tmp_path)
                os.remove(tmp_path) # Clean up the temp file
            else:
                # It's a sample image path, so just pass the path
                result = predict_file(image_data)
            
            sign_name = result['sign_name']
            confidence = result['confidence']
            
            # Display Results
            st.subheader("Result")
            if confidence >= 0.80:
                st.success(f"**Predicted sign:** {sign_name}")
            else:
                st.warning(f"**Predicted sign:** {sign_name} (Low Confidence)")
                
            st.write(f"**Confidence:** {confidence * 100:.2f}%")
            st.progress(float(confidence))
            
            st.info("Note: High confidence does not guarantee correctness. The model was trained on real GTSRB photos and may struggle with clean computer icons.")
            
    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")