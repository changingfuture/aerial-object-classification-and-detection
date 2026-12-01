import streamlit as st
from pathlib import Path
from PIL import Image
import sys
from ultralytics import YOLO

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Aerial Vision AI",
    page_icon="🦅",
    layout="wide"
)

# CUSTOM UI

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #e8eefc;
}
[data-testid="stMetric"] {
    background-color: #151f32;
    border: 1px solid #26344b;
    padding: 16px;
    border-radius: 12px;
}
[data-testid="stMetricLabel"] {
    color: #9eacc5;
}
[data-testid="stMetricValue"] {
    color: #e8eefc;
}
[data-testid="stFileUploader"] {
    background-color: #121c2d;
    border: 1px dashed #40516d;
    border-radius: 12px;
    padding: 10px;
}
div.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 3rem;
    font-weight: 600;
}
hr {
    border-color: #26344b;
}
</style>
""", unsafe_allow_html=True)

# PROJECT PATHS

project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "3. src"

model_path = (
    project_root
    / "4. models"
    / "detection"
    / "best.pt"
)

sys.path.append(str(src_path))

# LOAD YOLO MODEL

@st.cache_resource
def load_yolo():
    return YOLO(str(model_path))

model = load_yolo()

# LOAD CNN

cnn_available = False

try:
    from models.predict_cnn import predict_image as classify_image
    cnn_available = True

except Exception as e:
    cnn_available = False
    cnn_error = str(e)

# SIDEBAR

st.sidebar.title("⚙️ Model Settings")

st.sidebar.markdown("### Model Status")

st.sidebar.success("YOLOv8 · Object Detection")

if cnn_available:
    st.sidebar.success("CNN · Image Classification")
else:
    st.sidebar.error("CNN · Unavailable")

st.sidebar.divider()

confidence_threshold = st.sidebar.slider(
    "YOLO Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

st.sidebar.caption(
    "Adjust the threshold to control which detections are displayed."
)

st.sidebar.divider()
st.sidebar.markdown("### About")
st.sidebar.caption(
    "Aerial Vision AI uses deep learning to classify "
    "and detect birds and drones in images."
)

# HEADER

st.title("🦅 Aerial Vision AI")
st.markdown(
    "### Bird vs Drone Classification & Detection"
)
st.markdown(
    "Analyze aerial objects using two independent deep learning models."
)
st.divider()

# MODEL INFORMATION

info1, info2 = st.columns(2)

with info1:
    st.markdown("#### 🧠 CNN")
    st.caption(
        "Image Classification · Predicts the overall image class"
    )

with info2:
    st.markdown("#### 🎯 YOLOv8")
    st.caption(
        "Object Detection · Locates and identifies individual objects"
    )
st.divider()

# IMAGE UPLOAD

uploaded_file = st.file_uploader(
    "Upload an aerial image for analysis",
    type=["jpg", "jpeg", "png"]
)

# ANALYSIS

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("### Uploaded Image")
    st.image(
        image,
        use_container_width=True
    )
    if st.button("🚀 Analyze Image", type="primary"):

        # Create model result columns
        col1, col2 = st.columns(2, gap="large")

        # CNN CLASSIFICATION

        with col1:

            st.markdown("## 🧠 CNN")
            st.caption("Image-level classification")

            if cnn_available:

                label, probability = classify_image(image)

                if label == "drone":
                    class_confidence = float(probability)
                else:
                    class_confidence = 1 - float(probability)

                st.metric(
                    "Predicted Class",
                    label.upper()
                )
                st.metric(
                    "Classification Confidence",
                    f"{class_confidence * 100:.2f}%"
                )
                st.progress(class_confidence)
                st.info(
                    "The CNN predicts one class for the overall image."
                )
            else:
                st.error("CNN is unavailable.")
                if "cnn_error" in globals():
                    st.caption(cnn_error)


        # YOLO DETECTION

        with col2:
            st.markdown("## 🎯 YOLOv8")
            st.caption("Object-level detection")

            results = model.predict(
                source=image,
                conf=confidence_threshold,
                verbose=False
            )
            result = results[0]
            result_image = result.plot()
            st.image(
                result_image,
                channels="BGR",
                caption="Detected objects",
                use_container_width=True
            )

            # COLLECT DETECTIONS

            bird_count = 0
            drone_count = 0
            detections = []

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = result.names[class_id]

                if class_name.lower() == "bird":
                    bird_count += 1
                elif class_name.lower() == "drone":
                    drone_count += 1
                detections.append({
                    "class": class_name,
                    "confidence": confidence
                })

        # YOLO SUMMARY

        with col2:
            st.markdown("---")
            st.markdown("### Detection Summary")

            col_bird, col_drone, col_total = st.columns(3)

            col_bird.metric("🐦 Birds", bird_count)
            col_drone.metric("🚁 Drones", drone_count)
            col_total.metric("📦 Total", len(detections))

            # DETECTION DETAILS

            st.markdown("### Detection Details")

            if detections:
                for i, detection in enumerate(detections, start=1):
                    class_name = detection["class"]
                    confidence = detection["confidence"]

                    st.markdown(
                        f"**Object {i} — {class_name.upper()}**"
                    )
                    st.progress(confidence)
                    st.caption(
                        f"Confidence: {confidence * 100:.2f}%"
                    )

                    if confidence < 0.50:
                        st.warning(
                            "Low-confidence detection"
                        )
                    elif confidence < 0.70:
                        st.info(
                            "Moderate-confidence detection"
                        )
                    else:
                        st.success(
                            "High-confidence detection"
                        )
            else:
                st.info(
                    "No objects detected at the selected confidence threshold."
                )


# EMPTY STATE

else:
    st.info(
        "👆 Upload an image above to begin your analysis."
    )
    st.markdown("""
    **Supported formats:** JPG, JPEG, PNG

    **Models used:**
    - CNN — Image classification
    - YOLOv8 — Object detection
    """)