import streamlit as st

st.set_page_config(page_title="About Team", page_icon="👥", layout="wide")

st.title("👥 About the Team")
st.write("VTU 5th Semester CSE Mini Project — Traffic Sign Recognition System Using Deep Learning")

st.divider()

st.subheader("Project members")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Name:** _[Student Name 1]_")
    st.markdown("**USN:** _[USN 1]_")

with col2:
    st.markdown("**Name:** _[Student Name 2]_")
    st.markdown("**USN:** _[USN 2]_")

st.caption("Add or remove member blocks as needed.")

st.divider()

st.subheader("Project details")
st.markdown("**Guide:** _[Guide Name]_")
st.markdown("**Department:** _[Department Name]_")
st.markdown("**College:** _[College Name]_")

st.divider()

st.subheader("Tech stack")
st.markdown(
    "- **Python 3.11**\n"
    "- **TensorFlow / Keras** — CNN model training and inference\n"
    "- **OpenCV** — image reading and resizing\n"
    "- **Streamlit** — web interface\n"
    "- **Dataset:** GTSRB (German Traffic Sign Recognition Benchmark)"
)
