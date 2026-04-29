import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

# --- Configuration & Styling ---
st.set_page_config(
    page_title="Blood Cells Detector",
    page_icon="🩸",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Constants
PT_PATH = Path("blood_detector_model.pt")
CONF = 0.15
IOU = 0.7
IMGSZ = 640

WBC_SUBTYPES = {"Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil"}
COLOR_RBC = (0, 0, 255)
COLOR_PLATELETS = (0, 200, 0)
COLOR_WBC = (255, 80, 0)

# --- Helper Functions ---
@st.cache_resource
def load_model():
    # Cache the model to avoid reloading on every interaction
    if PT_PATH.exists():
        return YOLO(str(PT_PATH))
    else:
        st.error(f"❌ Model file not found: {PT_PATH.name}")
        return None

def color_for(name: str) -> tuple[int, int, int]:
    if name == "RBC":
        return COLOR_RBC
    if name == "Platelets":
        return COLOR_PLATELETS
    if name in WBC_SUBTYPES:
        return COLOR_WBC
    return (200, 200, 200)

def annotate_image(img_np, boxes_xyxy, classes, names):
    img = img_np.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, ft, bt = 0.4, 1, 1
    for (x1, y1, x2, y2), c in zip(boxes_xyxy, classes):
        name = names[int(c)]
        col = color_for(name)
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, bt)
        (tw, th), _ = cv2.getTextSize(name, font, fs, ft)
        ly = y1 - 2
        if ly - th - 2 < 0:
            ly = y1 + th + 4
        cv2.rectangle(img, (x1, ly - th - 2), (x1 + tw + 2, ly + 1), col, -1)
        cv2.putText(img, name, (x1 + 1, ly - 1), font, fs,
                    (255, 255, 255), ft, cv2.LINE_AA)
    return img

# --- Main App ---
def main():
    st.title("🩸 Blood Cells Detector ✨")
    st.markdown("### A minimalist & simple tool to detect blood cells in smears 🔬")
    st.write("Upload an image and let AI find Red Blood Cells, White Blood Cells, and Platelets! 🚀")

    model = load_model()

    uploaded_file = st.file_uploader("📂 Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Load Image
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        # Convert RGB to BGR for OpenCV processing/annotation
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        st.markdown("---")
        st.subheader("🔍 Analysis in progress...")

        with st.spinner("🤖 AI is looking at the cells... Please wait!"):
            if model:
                results = model.predict(
                    source=img_np, # PIL RGB numpy array
                    conf=CONF, iou=IOU, imgsz=IMGSZ,
                    save=False, verbose=False,
                )
                
                r = results[0]
                boxes = r.boxes.xyxy.cpu().numpy()
                classes = r.boxes.cls.cpu().numpy().astype(int)
                
                # Annotate image (BGR for OpenCV colors)
                annotated_bgr = annotate_image(img_bgr, boxes, classes, r.names)
                # Convert back to RGB for Streamlit
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                # Counts
                counts = Counter(r.names[int(c)] for c in classes)

                st.success("✨ Analysis Complete! ✨")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="📸 Original Image", use_column_width=True)
                with col2:
                    st.image(annotated_rgb, caption="🎨 Annotated Image", use_column_width=True)

                st.markdown("### 📊 Cell Counts Summary")
                st.write(f"**Total cells detected:** {len(boxes)} 🦠")
                
                # Format counts into a nice display
                if counts:
                    for cell_type, count in counts.items():
                        emoji = "🔴" if cell_type == "RBC" else "🟢" if cell_type == "Platelets" else "🔵"
                        st.write(f"- {emoji} **{cell_type}**: {count}")
                else:
                    st.write("🤷‍♀️ No cells detected.")

    st.markdown("---")
    st.markdown("Made with ❤️ and Streamlit")

if __name__ == "__main__":
    main()
