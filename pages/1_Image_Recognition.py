import streamlit as st
import os
import sys
import tempfile

# Ensure the root folder is in the path so predict.py works
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from predict import predict_file

st.title("🖼️ Image Recognition")

st.markdown("""
Upload a photo of a traffic sign and the model will predict which sign it is.
""")

# --- UPLOAD SECTION ---
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # Display the uploaded image
        st.image(uploaded_file, caption="Selected Image", width=300)
        
        with st.spinner("Analyzing image..."):
            # Save the uploaded file to a temporary file so OpenCV can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Call predict_file which returns a TUPLE: (class_id, sign_name, confidence, status)
            class_id, sign_name, confidence, status = predict_file(tmp_path)
            
            # Clean up the temp file
            os.remove(tmp_path)
        
        # --- DISPLAY RESULTS ---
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
