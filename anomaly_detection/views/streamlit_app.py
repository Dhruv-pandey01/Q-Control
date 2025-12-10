"""
Streamlit UI for Screw Anomaly Detection.
Beautiful, modern interface for detecting defects in screw images.
"""

import sys
from pathlib import Path
import tempfile
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import numpy as np
from PIL import Image

# Import our improved detector
from improved_detector import ImprovedAnomalyDetector

# Page configuration
st.set_page_config(
    page_title="Screw Anomaly Detector",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    /* Dark theme with gradients */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 3rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.4);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Prediction cards */
    .prediction-good {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 20px 40px rgba(16, 185, 129, 0.4);
        border: 3px solid #34d399;
    }
    
    .prediction-bad {
        background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 20px 40px rgba(239, 68, 68, 0.4);
        border: 3px solid #f87171;
    }
    
    .prediction-label {
        font-size: 3.5rem;
        font-weight: 900;
        color: white;
        text-transform: uppercase;
        letter-spacing: 5px;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
    }
    
    .score-display {
        font-size: 1.8rem;
        color: rgba(255,255,255,0.95);
        margin-top: 1rem;
        font-weight: 600;
    }
    
    /* Stats cards */
    .stat-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
        margin: 0.5rem;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #60a5fa;
    }
    
    .stat-label {
        color: rgba(255,255,255,0.7);
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Upload area */
    .upload-area {
        background: rgba(255,255,255,0.05);
        border: 3px dashed rgba(102, 126, 234, 0.5);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .upload-area:hover {
        border-color: rgba(102, 126, 234, 0.8);
        background: rgba(255,255,255,0.08);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2.5rem;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.5);
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(59, 130, 246, 0.1);
        border-left: 4px solid #3b82f6;
        padding: 1rem 1.5rem;
        border-radius: 0 10px 10px 0;
        margin: 1rem 0;
    }
    
    /* Sample images grid */
    .sample-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_detector():
    """Load the trained detector."""
    # Try improved detector first
    improved_path = Path(__file__).parent.parent / "saved_models" / "improved_anomaly_detector.pkl"
    simple_path = Path(__file__).parent.parent / "saved_models" / "simple_anomaly_detector.pkl"
    
    if improved_path.exists():
        detector = ImprovedAnomalyDetector(backbone="resnet50")
        detector.load(str(improved_path))
        return detector
    elif simple_path.exists():
        # Fall back to simple detector
        from simple_detector import SimpleAnomalyDetector
        detector = SimpleAnomalyDetector()
        detector.load(str(simple_path))
        return detector
    
    return None


def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🔩 Screw Anomaly Detector</h1>
        <p>AI-Powered Quality Control for Manufacturing</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar."""
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        
        detector = load_detector()
        
        if detector is not None:
            st.success("✅ Model Loaded (Improved)")
            
            st.markdown("---")
            st.markdown("### 🎚️ Threshold Info")
            
            # Show current threshold
            if hasattr(detector, 'raw_threshold'):
                st.metric("Threshold", f"{detector.raw_threshold:.2f}")
            else:
                st.metric("Threshold", f"{detector.threshold:.2f}")
            
            st.info("The improved model uses an adaptive threshold based on training data statistics.")
        else:
            st.error("❌ Model Not Found")
            st.info("Please train the model first by running:\n`python improved_detector.py`")
        
        st.markdown("---")
        st.markdown("### 📊 Dataset Info")
        data_path = Path(__file__).parent.parent.parent / "Data" / "screw"
        
        if data_path.exists():
            train_count = len(list((data_path / "train" / "good").glob("*.png")))
            test_count = sum(1 for _ in (data_path / "test").rglob("*.png"))
            
            st.markdown(f"""
            - **Training**: {train_count} images
            - **Testing**: {test_count} images
            - **Anomaly Types**: 5
            """)
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        This system uses deep learning to detect defects in screw images.
        
        **Detectable Defects:**
        - Manipulated Front
        - Scratch Head
        - Scratch Neck
        - Thread Side
        - Thread Top
        """)


def render_prediction(result: dict, image: Image.Image):
    """Render the prediction result."""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📷 Uploaded Image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Detection Result")
        
        prediction = result["prediction"]
        score = result["anomaly_score"]
        
        if prediction == "bad":
            st.markdown(f"""
            <div class="prediction-bad">
                <div class="prediction-label">⚠️ DEFECT</div>
                <div class="score-display">Score: {score:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
            st.error("**Action Required:** This screw may have a defect and should be inspected.")
        else:
            st.markdown(f"""
            <div class="prediction-good">
                <div class="prediction-label">✅ GOOD</div>
                <div class="score-display">Score: {score:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
            st.success("**All Clear:** This screw passes quality inspection.")
        
        # Additional metrics
        st.markdown("<br>", unsafe_allow_html=True)
        col2a, col2b = st.columns(2)
        with col2a:
            confidence = (1 - abs(score - result["threshold"])) * 100
            st.metric("Confidence", f"{min(confidence, 100):.1f}%")
        with col2b:
            st.metric("Threshold", f"{result['threshold']:.2f}")


def render_upload_section():
    """Render the upload section."""
    st.markdown("## 📤 Upload Image for Analysis")
    
    detector = load_detector()
    
    if detector is None:
        st.error("Model not loaded. Please train the model first.")
        return
    
    uploaded_file = st.file_uploader(
        "Choose a screw image...",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Upload a clear image of a screw for quality inspection"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔍 Analyze Image", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    # Save temp file
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        image.save(tmp.name)
                        temp_path = tmp.name
                    
                    try:
                        result = detector.predict(temp_path)
                        render_prediction(result, image)
                    finally:
                        if os.path.exists(temp_path):
                            os.unlink(temp_path)


def render_sample_section():
    """Render sample images section."""
    st.markdown("## 🖼️ Sample Images")
    
    detector = load_detector()
    data_path = Path(__file__).parent.parent.parent / "Data" / "screw" / "test"
    
    if not data_path.exists():
        st.warning("Sample images not found.")
        return
    
    categories = [d.name for d in data_path.iterdir() if d.is_dir()]
    
    selected_category = st.selectbox(
        "Select Category",
        categories,
        format_func=lambda x: f"{'✅ ' if x == 'good' else '❌ '}{x.replace('_', ' ').title()}"
    )
    
    category_path = data_path / selected_category
    images = list(category_path.glob("*.png"))[:8]
    
    if images:
        cols = st.columns(4)
        for i, img_path in enumerate(images):
            with cols[i % 4]:
                img = Image.open(img_path)
                st.image(img, caption=img_path.name, use_container_width=True)
                
                if detector and st.button(f"Analyze", key=f"sample_{i}"):
                    result = detector.predict(str(img_path))
                    if result["is_anomaly"]:
                        st.error(f"Defect! Score: {result['anomaly_score']:.3f}")
                    else:
                        st.success(f"Good! Score: {result['anomaly_score']:.3f}")


def main():
    """Main application."""
    render_header()
    render_sidebar()
    
    tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "🖼️ Samples", "📈 About"])
    
    with tab1:
        render_upload_section()
    
    with tab2:
        render_sample_section()
    
    with tab3:
        st.markdown("""
        ## About This System
        
        This anomaly detection system uses a **deep learning approach** to identify defects
        in screw images. The system is trained on normal (good) images and learns to 
        detect any deviations from the normal pattern.
        
        ### How It Works
        
        1. **Feature Extraction**: A pretrained ResNet-18 neural network extracts 
           visual features from each image.
        
        2. **Statistical Modeling**: The system learns the statistical distribution 
           of features from normal screws using Mahalanobis distance.
        
        3. **Anomaly Detection**: New images are compared against the learned 
           distribution. Images that differ significantly are flagged as anomalous.
        
        ### Model Details
        
        - **Backbone**: ResNet-18 (pretrained on ImageNet)
        - **Method**: Mahalanobis distance with Ledoit-Wolf covariance estimation
        - **Training Data**: 320 normal screw images
        - **Detection Types**: 5 anomaly categories
        
        ### Usage Tips
        
        - Use clear, well-lit images for best results
        - Center the screw in the image
        - Adjust the threshold slider for sensitivity tuning
        """)


if __name__ == "__main__":
    main()
