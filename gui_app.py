import os
from pathlib import Path

import streamlit as st

from batch_runner import run_single_image
from model_loader import load_model
from results_schema import PipelineConfig

st.set_page_config(page_title="QC Station", layout="wide", page_icon="🔍")

# Initialize session state for navigation and results
if "results" not in st.session_state:
    st.session_state.results = []
if "temp_paths" not in st.session_state:
    st.session_state.temp_paths = []
if "current_index" not in st.session_state:
    st.session_state.current_index = 0

@st.cache_resource
def get_model(model_path: str):
    return load_model(model_path)

# --- LEFT PANEL: Sidebar ---
st.sidebar.title("🔍 QC Station")
st.sidebar.markdown("Upload images and configure thresholds.")

uploaded_files = st.sidebar.file_uploader(
    "1. Upload Images", 
    accept_multiple_files=True, 
    type=['png', 'jpg', 'jpeg', 'bmp', 'webp']
)

st.sidebar.markdown("### 2. Threshold Configuration")
severity_input = st.sidebar.selectbox("Base Mode", options=["lenient", "balanced", "strict"], index=1)

# Define preset mapping (Detection Thresh, Defect Thresh) matching decision_logic.py
severity_map = {
    "lenient": (0.40, 0.50),
    "balanced": (0.60, 0.65),
    "strict": (0.80, 0.80),
}
base_det, base_def = severity_map[severity_input]

st.sidebar.markdown("**Class Thresholds**")
th_bolt_head = st.sidebar.slider("Bolt Head", 0.0, 1.0, base_det)
th_good_bolt = st.sidebar.slider("Good Bolt", 0.0, 1.0, base_det)
th_bad_bolt = st.sidebar.slider("Bad Bolt", 0.0, 1.0, base_def)
th_rust = st.sidebar.slider("Rust", 0.0, 1.0, base_def)
th_damaged = st.sidebar.slider("Damaged Threads", 0.0, 1.0, base_def)

model_path_input = st.sidebar.text_input("Model Path", value="best.pt")

if st.sidebar.button("Run Inspection", type="primary", use_container_width=True):
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one image.")
    elif not os.path.exists(model_path_input):
        st.sidebar.error(f"Model file not found at: {model_path_input}")
    else:
        config = PipelineConfig(
            model_path=model_path_input,
            output_dir="outputs/gui_run",
            severity_mode=severity_input,
            class_thresholds={
                "Bolt Head": th_bolt_head,
                "Good Bolt": th_good_bolt,
                "Bad Bolt": th_bad_bolt,
                "Rust": th_rust,
                "Damaged Threads": th_damaged
            }
        )
        
        try:
            model = get_model(str(config.model_path))
            temp_dir = Path("outputs/temp_uploads")
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            new_results = []
            new_paths = []
            
            with st.spinner("Processing images..."):
                for i, uploaded_file in enumerate(uploaded_files):
                    temp_path = temp_dir / f"{i}_{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    result = run_single_image(model, str(temp_path), config)
                    new_results.append((uploaded_file.name, result, config.class_thresholds))
                    new_paths.append(str(temp_path))
            
            st.session_state.results = new_results
            st.session_state.temp_paths = new_paths
            st.session_state.current_index = 0
            
        except Exception as e:
            st.sidebar.error(f"Execution error: {e}")

# --- MAIN WORKSPACE ---
if st.session_state.results:
    total_images = len(st.session_state.results)
    idx = st.session_state.current_index
    
    filename, result, class_thresholds = st.session_state.results[idx]
    orig_img_path = st.session_state.temp_paths[idx]
    
    # Navigation Header
    nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
    with nav_col1:
        if st.button("⬅ Previous", disabled=(idx == 0)):
            st.session_state.current_index -= 1
            st.rerun()
    with nav_col2:
        st.markdown(f"<h3 style='text-align: center;'>Image {idx + 1} of {total_images}</h3>", unsafe_allow_html=True)
    with nav_col3:
        if st.button("Next ➡", disabled=(idx == total_images - 1)):
            st.session_state.current_index += 1
            st.rerun()
            
    st.divider()
            
    # Center & Right Panels (Side by side images + Compact report)
    img_col1, img_col2, report_col = st.columns([1.2, 1.2, 1.0])
    
    with img_col1:
        st.image(orig_img_path, caption="Original Image", use_container_width=True)
        
    with img_col2:
        st.image(result.output_image_path, caption="Annotated Result", use_container_width=True)
        
    with report_col:
        st.markdown("### Inspection Report")
        
        display_decision = "APPROVE" if result.final_decision == "PASS" else "REJECT"
        if display_decision == "APPROVE":
            st.success(f"**Final Decision: {display_decision}**")
        else:
            st.error(f"**Final Decision: {display_decision}**")
            
        st.write(f"**File:** {filename}")
        st.write(f"**Reason:** {result.reason}")
        
        st.markdown("#### Class Details")
        
        def get_max_conf(cls_name: str) -> float:
            confs = [d.confidence for d in result.detections if d.class_name == cls_name]
            return max(confs) if confs else 0.0
            
        details = []
        for cls_name, th in class_thresholds.items():
            conf = get_max_conf(cls_name)
            if conf > 0:
                status = "Above" if conf >= th else "Below"
                details.append({
                    "Class": cls_name,
                    "Conf": f"{conf:.0%}",
                    "Thresh": f"{th:.0%}",
                    "Status": status
                })
            else:
                details.append({
                    "Class": cls_name,
                    "Conf": "Not Detected",
                    "Thresh": f"{th:.0%}",
                    "Status": "Not Detected"
                })
                
        st.table(details)
else:
    st.info("👈 Upload images and click 'Run Inspection' to start the QC workflow.")
