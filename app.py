import streamlit as st

# Page configuration
st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🛣️",
    layout="wide"
)

# Application title
st.title("🛣️ RoadVision AI")
st.subheader("AI-Powered Road Damage Detection System")

st.write(
    "Detect potholes and road cracks using deep learning "
    "and computer vision."
)

# Sidebar
st.sidebar.title("Settings")

# Model selection
model_name = st.sidebar.selectbox(
    "Select Model",
    ["YOLO11s", "YOLO11n"]
)

# Confidence threshold
confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.0,
    value=0.20,
    step=0.05
)

# Navigation
option = st.sidebar.radio(
    "Select Feature",
    [
        "Home",
        "Image Detection",
        "Video Detection",
        "Webcam Detection",
        "Model Performance"
    ]
)

# Home page
if option == "Home":

    st.header("Welcome to RoadVision AI")

    st.write("Our system detects four types of road damage:")

    st.markdown("""
    - Longitudinal Crack
    - Transverse Crack
    - Alligator Crack
    - Pothole
    """)

    st.info("Select a feature from the sidebar to get started.")

else:
    st.header(option)
    st.info("This feature will be implemented in the next steps.")