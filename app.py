import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import time
import io
from collections import Counter

import cv2
import tempfile
import os
# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🛣️",
    layout="wide"
)


# ==========================================
# 2. MODEL LOADING
# ==========================================

MODELS_DIR = Path(__file__).resolve().parent / "saved_models"


@st.cache_resource
def load_model(model_name):

    if model_name == "YOLO11s":
        model_path = MODELS_DIR / "yolo11s.pt"
    else:
        model_path = MODELS_DIR / "yolo11n.pt"

    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model: {model_path}")

    model = YOLO(str(model_path))
    model.to("cpu")

    return model


# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("🛣️ RoadVision AI")

st.subheader("AI-Powered Road Damage Detection System")

st.write(
    "Detect potholes and road cracks using deep learning "
    "and computer vision."
)


# ==========================================
# 4. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Settings")

# Model selection
model_name = st.sidebar.selectbox(
    "Select Model",
    ["YOLO11s", "YOLO11n"]
)

# Load selected model
try:

    with st.spinner("Loading model..."):
        model = load_model(model_name)

    st.sidebar.success(f"{model_name} loaded successfully")

    st.sidebar.write("Device: CPU")
    st.sidebar.write("Number of classes:", len(model.names))

except Exception as e:

    st.error(f"Unable to load model: {e}")
    st.stop()


# Confidence threshold
confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.0,
    value=0.20,
    step=0.05
)

st.sidebar.divider()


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


# ==========================================
# 5. HOME PAGE
# ==========================================

if option == "Home":

    st.header("Welcome to RoadVision AI")

    st.write(
        "RoadVision AI is an intelligent road damage detection "
        "system developed using Deep Learning and Computer Vision."
    )

    st.subheader("Road Damage Categories")

    col1, col2, col3, col4 = st.columns(4)

    col1.info("Longitudinal Crack")
    col2.info("Transverse Crack")
    col3.info("Alligator Crack")
    col4.info("Pothole")

    st.subheader("Application Features")

    st.markdown("""
    - Image-based road damage detection
    - Video-based road damage detection
    - Webcam-based road damage detection
    - Bounding boxes and confidence scores
    - Automatic object counting
    - Adjustable confidence threshold
    - Model performance comparison
    """)

    st.subheader("Available Models")

    model_df = pd.DataFrame({
        "Model": ["YOLO11n", "YOLO11s"],
        "Model Size": ["5.22 MB", "18.29 MB"],
        "Validation mAP50": ["18.60%", "30.97%"],
        "Description": [
            "Lightweight model",
            "Higher detection accuracy"
        ]
    })

    st.dataframe(
        model_df,
        hide_index=True,
        use_container_width=True
    )

    st.info("Select a feature from the sidebar to get started.")


# ==========================================
# 6. IMAGE DETECTION
# ==========================================

elif option == "Image Detection":

    st.header("📷 Image Detection")

    st.write(
        "Upload a road image to identify potholes "
        "and different types of road cracks."
    )

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        # Read uploaded image
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width=450
        )

        # Clear previous results when settings or image change
        detection_key = (
            uploaded_file.getvalue(),
            model_name,
            confidence
        )

        if st.session_state.get("detection_key") != detection_key:

            st.session_state.pop("image_result", None)
            st.session_state["detection_key"] = detection_key

        # Detection button
        if st.button("Detect Road Damage", type="primary"):

            with st.spinner("Detecting road damage..."):

                start_time = time.time()

                # Perform prediction
                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=640,
                    device="cpu",
                    verbose=False
                )

                processing_time = time.time() - start_time

                result = results[0]

                # Draw bounding boxes
                detected_image = result.plot()

                # Convert BGR to RGB
                detected_image = detected_image[:, :, ::-1].copy()

                # Extract class IDs
                class_ids = (
                    result.boxes.cls.cpu().numpy().astype(int)
                )

                class_names = [
                    model.names[class_id]
                    for class_id in class_ids
                ]

                # Extract confidence scores
                confidence_scores = (
                    result.boxes.conf.cpu().numpy()
                )

                # Save results in session state
                st.session_state["image_result"] = {
                    "detected_image": detected_image,
                    "class_names": class_names,
                    "confidence_scores": confidence_scores,
                    "processing_time": processing_time
                }

        # Display saved detection results
        if "image_result" in st.session_state:

            output = st.session_state["image_result"]

            detected_image = output["detected_image"]
            class_names = output["class_names"]
            confidence_scores = output["confidence_scores"]
            processing_time = output["processing_time"]

            total_objects = len(class_names)

            st.success("Detection completed successfully!")

            # Display original and detected images
            st.subheader("Detection Results")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    detected_image,
                    caption="Detected Road Damage",
                    use_container_width=True
                )

            # Detection summary
            st.subheader("📊 Detection Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Detections",
                total_objects
            )

            col2.metric(
                "Processing Time",
                f"{processing_time:.2f} sec"
            )

            col3.metric(
                "Model Used",
                model_name
            )

            average_confidence = (
                np.mean(confidence_scores) * 100
                if total_objects > 0
                else 0
            )

            col4.metric(
                "Average Confidence",
                f"{average_confidence:.2f}%"
                if total_objects > 0
                else "N/A"
            )

            # Count detected damage types
            counts = Counter(class_names)

            if total_objects > 0:

                st.subheader("Damage Distribution")

                count_df = pd.DataFrame({
                    "Damage Type": list(counts.keys()),
                    "Count": list(counts.values())
                })

                col1, col2 = st.columns(2)

                with col1:

                    st.dataframe(
                        count_df,
                        hide_index=True,
                        use_container_width=True
                    )

                with col2:

                    st.bar_chart(
                        count_df.set_index("Damage Type")
                    )

                # Individual detection details
                st.subheader("Detection Details")

                details_df = pd.DataFrame({
                    "Detection ID": range(1, total_objects + 1),
                    "Damage Type": class_names,
                    "Confidence (%)": np.round(
                        confidence_scores * 100,
                        2
                    )
                })

                st.dataframe(
                    details_df,
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.warning(
                    "No road damage detected at the "
                    "selected confidence threshold."
                )

            # Convert detected image into downloadable format
            output_image = Image.fromarray(detected_image)

            buffer = io.BytesIO()

            output_image.save(buffer, format="PNG")

            st.download_button(
                label="Download Detected Image",
                data=buffer.getvalue(),
                file_name="roadvision_detection.png",
                mime="image/png"
            )

            st.caption(
                "Detection results are AI predictions and "
                "should not replace professional road inspections."
            )


# ==========================================
# 7. VIDEO DETECTION
# ==========================================


elif option == "Video Detection":

    st.header("🎥 Video Detection")

    st.write("Upload a road video to detect road damage.")

    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "avi", "mov"]
    )

    frame_skip = st.slider(
        "Process every Nth frame",
        min_value=1,
        max_value=5,
        value=3
    )

    if uploaded_video is not None:

        video_key = (
            uploaded_video.getvalue(), model_name, confidence, frame_skip
        )
        if st.session_state.get("video_key") != video_key:
            st.session_state.pop("video_result", None)
            st.session_state["video_key"] = video_key

        st.video(uploaded_video)

        if st.button("Start Video Detection", type="primary"):

            with tempfile.TemporaryDirectory() as temp_dir:

                # Save uploaded video temporarily
                input_path = os.path.join(
                    temp_dir, "input_video.mp4"
                )

                output_path = os.path.join(
                    temp_dir, "detected_video.mp4"
                )

                with open(input_path, "wb") as f:
                    f.write(uploaded_video.getvalue())

                # Read video
                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error("Unable to open video.")
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)

                if fps <= 0:
                    fps = 30

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                # Create output video
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps / frame_skip,
                    (width, height)
                )

                if not writer.isOpened():
                    cap.release()
                    st.error("Unable to create output video.")
                    st.stop()

                # Streamlit display elements
                progress_bar = st.progress(0)
                video_placeholder = st.empty()
                status_placeholder = st.empty()

                frame_number = 0
                processed_frames = 0
                total_detections = 0

                damage_counts = Counter()

                start_time = time.time()

                try:

                    while cap.isOpened():

                        ret, frame = cap.read()

                        if not ret:
                            break

                        frame_number += 1

                        # Skip frames to improve CPU speed
                        if (frame_number - 1) % frame_skip != 0:
                            continue

                        # Perform detection
                        results = model.predict(
                            source=frame,
                            conf=confidence,
                            imgsz=640,
                            device="cpu",
                            verbose=False
                        )

                        result = results[0]

                        # Draw bounding boxes
                        annotated_frame = result.plot()

                        writer.write(annotated_frame)

                        processed_frames += 1
                        total_detections += len(result.boxes)

                        # Count detected classes
                        class_ids = (
                            result.boxes.cls.cpu().numpy().astype(int)
                        )

                        for class_id in class_ids:
                            damage_counts[model.names[class_id]] += 1

                        # Display detected frame
                        video_placeholder.image(
                            annotated_frame,
                            channels="BGR",
                            use_container_width=True
                        )

                        elapsed = time.time() - start_time

                        processing_fps = (
                            processed_frames / max(elapsed, 0.001)
                        )

                        status_placeholder.write(
                            f"Processed frames: {processed_frames} | "
                            f"Processing FPS: {processing_fps:.2f}"
                        )

                        if total_frames > 0:

                            progress_bar.progress(
                                min(frame_number / total_frames, 1.0)
                            )

                finally:

                    cap.release()
                    writer.release()

                processing_time = time.time() - start_time

                if processed_frames == 0:
                    st.error("No video frames were processed.")
                    st.stop()

                progress_bar.progress(1.0)

                # Store results
                with open(output_path, "rb") as f:
                    video_bytes = f.read()

                st.session_state["video_result"] = {
                    "video": video_bytes,
                    "processed_frames": processed_frames,
                    "total_detections": total_detections,
                    "processing_time": processing_time,
                    "damage_counts": dict(damage_counts),
                    "model_name": model_name
                }

        # Display completed video results
        if "video_result" in st.session_state:

            output = st.session_state["video_result"]

            st.success("Video detection completed!")

            st.subheader("📊 Video Detection Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Processed Frames",
                output["processed_frames"]
            )

            col2.metric(
                "Total Frame Detections",
                output["total_detections"]
            )

            col3.metric(
                "Processing Time",
                f"{output['processing_time']:.2f} sec"
            )

            col4.metric(
                "Processing FPS",
                f"{output['processed_frames'] / max(output['processing_time'], 0.001):.2f}"
            )

            st.write("Model used:", output["model_name"])

            if output["damage_counts"]:

                st.subheader("Damage Distribution")

                count_df = pd.DataFrame({
                    "Damage Type": list(
                        output["damage_counts"].keys()
                    ),
                    "Count": list(
                        output["damage_counts"].values()
                    )
                })

                st.dataframe(
                    count_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.bar_chart(
                    count_df.set_index("Damage Type")
                )

            st.download_button(
                label="Download Detected Video",
                data=output["video"],
                file_name="roadvision_detected.mp4",
                mime="video/mp4"
            )

            st.caption(
                "Counts represent detections across processed "
                "frames, not unique road damage locations."
            )


# ==========================================
# 8. WEBCAM DETECTION
# ==========================================

elif option == "Webcam Detection":

    st.header("📹 Webcam Detection")
    st.write("Use your local webcam for near-real-time detection.")
    st.caption("Local computer only. CPU inference may be slow.")

    run_camera = st.checkbox("Start Webcam")

    if run_camera:
        frame_placeholder = st.empty()
        stats_placeholder = st.empty()
        cap = cv2.VideoCapture(0)

        try:
            if not cap.isOpened():
                st.error("Unable to access webcam.")
                st.stop()

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            while run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Unable to read camera frame.")
                    break

                start_time = time.time()
                result = model.predict(
                    source=frame, conf=confidence, imgsz=640,
                    device="cpu", verbose=False
                )[0]
                annotated_frame = result.plot()
                fps = 1 / max(time.time() - start_time, 0.001)

                cv2.putText(
                    annotated_frame, f"FPS: {fps:.2f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                )
                frame_placeholder.image(
                    annotated_frame, channels="BGR", use_container_width=True
                )
                stats_placeholder.write(
                    f"Model: {model_name} | Detections: {len(result.boxes)} | "
                    f"Inference FPS: {fps:.2f}"
                )
        finally:
            cap.release()
    else:
        st.info("Enable Start Webcam to begin detection.")


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================


elif option == "Model Performance":

    st.header("📊 Model Performance Dashboard")

    st.write(
        "Performance comparison of Custom CNN, "
        "MobileNetV2 and YOLO models."
    )

    # Evaluation directory
    EVALUATION_DIR = (
        Path(__file__).resolve().parent / "evaluation"
    )

    # Best model summary
    st.subheader("🏆 Best Performing Model - YOLO11s")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Validation mAP50", "30.97%")
    col2.metric("Validation mAP50-95", "13.24%")
    col3.metric("Precision", "64.00%")
    col4.metric("Recall", "29.50%")

    st.divider()

    # Model comparison table
    st.subheader("Model Comparison")

    comparison_df = pd.DataFrame({
        "Model": [
            "Scratch CNN V1",
            "Scratch CNN V2",
            "MobileNetV2",
            "YOLO11n",
            "YOLO11s"
        ],
        "Epochs": [30, 35, 5, 5, 30],
        "mAP50 (%)": [
            np.nan, 1.03, 5.48, 18.60, 30.97
        ],
        "mAP50-95 (%)": [
            np.nan, 0.28, 1.45, 7.74, 13.24
        ],
        "Model Size (MB)": [
            67.55, 67.55, 18.39, 5.22, 18.29
        ]
    })

    st.dataframe(
        comparison_df,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Scratch CNN V1 mAP values are unavailable."
    )

    # Performance comparison chart
    st.subheader("Detection Performance Comparison")

    st.bar_chart(
        comparison_df.set_index("Model")[
            ["mAP50 (%)", "mAP50-95 (%)"]
        ].dropna()
    )

    # Model size comparison
    st.subheader("Model Size Comparison")

    st.bar_chart(
        comparison_df.set_index("Model")[
            "Model Size (MB)"
        ]
    )

    # Saved evaluation chart
    chart_path = EVALUATION_DIR / "model_comparison.png"

    if chart_path.exists():

        st.subheader("Training Evaluation Chart")

        st.image(
            str(chart_path),
            use_container_width=True
        )

    st.divider()

    # Test dataset evaluation
    st.subheader("YOLO11s - Test Dataset Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Precision", "60.60%")
    col2.metric("Recall", "30.66%")
    col3.metric("mAP50", "33.74%")
    col4.metric("mAP50-95", "14.89%")

    # Class-wise performance
    st.subheader("Class-wise Test Performance")

    class_df = pd.DataFrame({
        "Damage Type": [
            "Longitudinal Crack",
            "Transverse Crack",
            "Alligator Crack",
            "Pothole"
        ],
        "mAP50 (%)": [
            26.40, 14.80, 58.20, 35.60
        ],
        "mAP50-95 (%)": [
            11.70, 6.15, 27.40, 14.30
        ]
    })

    st.dataframe(
        class_df,
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        class_df.set_index("Damage Type")
    )

    # Model recommendations
    st.subheader("Model Recommendations")

    col1, col2 = st.columns(2)

    with col1:

        st.success("YOLO11s - Best Observed Detection Performance")

        st.write(
            "Recommended for image detection and "
            "offline video analysis."
        )

    with col2:

        st.info("YOLO11n - Lightweight Model")

        st.write(
            "Recommended when lower computational "
            "requirements are preferred."
        )

    # Download comparison report
    st.download_button(
        label="Download Model Comparison Report",
        data=comparison_df.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

    st.warning(
        "Models were trained using different configurations. "
        "This comparison is not a controlled experiment. "
        "Limited recall makes the system unsuitable for "
        "safety-critical road inspections."
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "RoadVision AI | Deep Learning & Computer Vision | "
    "Powered by YOLO11"
)
