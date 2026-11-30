import streamlit as st
import os
import sys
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
    sample_files = [f for f in os.listdir(dataset_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if sample_files:
        selected_sample = st.selectbox("Select a sample from the dataset:", sample_files)
        
        if st.button("Load Sample"):
            img_path = os.path.join(dataset_dir, selected_sample)
            st.session_state['uploaded_image'] = img_path
else:
    st.warning("Sample dataset folder not found on the server.")

st.divider()

# --- UPLOAD SECTION ---
st.subheader("Or upload your own image")
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

# Logic to determine which image to show
image_to_process = None

if uploaded_file is not None:
    image_to_process = uploaded_file
elif 'uploaded_image' in st.session_state:
    image_to_process = st.session_state['uploaded_image']

# --- PREDICTION SECTION ---
if image_to_process is not None:
    try:
        # Display the image
        st.image(image_to_process, caption="Selected Image", width=300)
        
        with st.spinner("Analyzing image..."):
            # Call the predict function from predict.py
            # Note: predict_file might need a file path or file object depending on how you wrote it.
            # We'll pass the image_to_process directly.
            result = predict_file(image_to_process)
            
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