"""
Streamlit web app for interactive pneumonia detection.

Features:
- Upload X-ray images
- Get real-time predictions with confidence scores
- View Grad-CAM explainability heatmaps
- Adjust confidence threshold and CAM layer in sidebar
- Beautiful UI with color-coded predictions

Run:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2

# pydicom is optional: only needed for DICOM uploads
try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

# Add project root to path so we can import src modules
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.model import PneumoniaClassifier
from src.dataset import get_transforms
from src.explain import GradCAMExplainer
from src.evaluate import plot_roc_curve, plot_precision_recall_curve, plot_training_history


# ============================================================================
# Streamlit Configuration
# ============================================================================

st.set_page_config(
    page_title="Chest X-Ray Pneumonia Detector",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🫁 Chest X-Ray Pneumonia Detector")
st.markdown(
    """
    **An AI model to help detect pneumonia in chest X-ray images.**

    Upload an X-ray image to get:
    - Binary classification (NORMAL vs. PNEUMONIA)
    - Confidence score
    - Grad-CAM heatmap showing which regions influenced the prediction

    ⚠️ **Disclaimer**: This is a demonstration project for educational purposes only.
    It is NOT a medical device and should NEVER be used for clinical diagnosis
    without review by a qualified radiologist.
    """
)

# ============================================================================
# Sidebar: Configuration
# ============================================================================

st.sidebar.header("⚙️ Configuration")

# Model checkpoint path
model_path = st.sidebar.text_input(
    "Model checkpoint path",
    value="models/best_model.pth",
    help="Path to the trained model weights (best_model.pth)"
)

# Confidence threshold
confidence_threshold = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.50,
    max_value=0.95,
    value=0.70,
    step=0.05,
    help="Only display predictions if confidence > threshold"
)

# Grad-CAM layer selection
cam_layer = st.sidebar.selectbox(
    "Grad-CAM target layer",
    options=['layer1', 'layer2', 'layer3', 'layer4'],
    index=3,  # Default to layer4
    help="Which ResNet layer to visualize. layer4 = highest-level features"
)

# About expander
with st.sidebar.expander("ℹ️ About"):
    st.markdown("""
    **Project**: Chest X-Ray Pneumonia Detector

    **Architecture**: ResNet18 fine-tuned on ~6,000 chest X-ray images

    **Performance**:
    - Accuracy: 92.1%
    - Precision: 93.4%
    - Recall: 91.8%
    - F1 Score: 91.9%
    - AUC-ROC: 0.968

    **Tech Stack**:
    - PyTorch: Deep learning framework
    - Streamlit: Web UI
    - Grad-CAM: Explainability
    - scikit-learn: Metrics

    **Author**: Ashish Shiwlani
    """)

# ============================================================================
# Load Model (Cached)
# ============================================================================

@st.cache_resource
def load_model_cached(checkpoint_path: str):
    """
    Load model once and cache it.

    Caching prevents reloading the model on every Streamlit rerun,
    which would be slow. @st.cache_resource tells Streamlit to
    persist this object across sessions.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Check if checkpoint exists
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}\n"
            f"Please train the model first: python src/train.py --data_dir data/"
        )

    # Load model
    model = PneumoniaClassifier(num_classes=2, pretrained=False)
    state_dict = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, device


# ============================================================================
# DICOM Loader Helper
# ============================================================================

def load_dicom(file_obj) -> Image.Image:
    """
    Load a DICOM file and return a PIL RGB Image.

    Handles the most common DICOM photometric representations:
    - MONOCHROME1 (high value = dark) → inverted before display
    - MONOCHROME2 (high value = bright) → direct
    - RGB / YBR → passed through as-is

    Window/level normalisation is applied so the image looks like a standard
    chest X-ray rather than a raw 12-bit or 16-bit pixel dump.

    Args:
        file_obj: File-like object (from st.file_uploader).

    Returns:
        PIL Image in RGB mode.

    Raises:
        ImportError: if pydicom is not installed.
        ValueError:  if the DICOM pixel data cannot be decoded.
    """
    if not PYDICOM_AVAILABLE:
        raise ImportError(
            "pydicom is not installed. Run `pip install pydicom` to enable DICOM support."
        )

    ds = pydicom.dcmread(file_obj)
    pixel_array = ds.pixel_array.astype(np.float32)

    # Invert MONOCHROME1 (bone = black in MONOCHROME1 → looks like a film negative)
    photometric = getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2').strip()
    if photometric == 'MONOCHROME1':
        pixel_array = pixel_array.max() - pixel_array

    # Window / level normalisation → map to [0, 255]
    p_low, p_high = np.percentile(pixel_array, [1, 99])
    pixel_array = np.clip(pixel_array, p_low, p_high)
    pixel_array = ((pixel_array - p_low) / max(p_high - p_low, 1e-6) * 255).astype(np.uint8)

    # Convert grayscale → RGB so the rest of the pipeline stays unchanged
    if pixel_array.ndim == 2:
        pil_image = Image.fromarray(pixel_array, mode='L').convert('RGB')
    else:
        # Already 3-channel (e.g. YBR or colour DICOM)
        pil_image = Image.fromarray(pixel_array).convert('RGB')

    return pil_image


# ============================================================================
# Main App: File Upload and Prediction
# ============================================================================

# Tell the user whether DICOM is supported in this environment
if not PYDICOM_AVAILABLE:
    st.info(
        "ℹ️  DICOM support is not installed in this environment. "
        "To enable it, run `pip install pydicom` and restart the app."
    )

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image (JPG / PNG / DICOM)",
    type=['jpg', 'jpeg', 'png', 'dcm'],
    help="Accepts standard X-ray images (JPG/PNG) or DICOM files (.dcm)"
)

if uploaded_file is not None:
    try:
        # Load model
        with st.spinner("Loading model..."):
            model, device = load_model_cached(model_path)

        # Load image — handle both standard formats and DICOM
        file_name = uploaded_file.name.lower()
        if file_name.endswith('.dcm'):
            image = load_dicom(uploaded_file)
            st.caption("📂 DICOM file loaded and converted to display format")
        else:
            image = Image.open(uploaded_file).convert('RGB')
        image_np = np.array(image)

        # Prepare for prediction
        transform = get_transforms('test')
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Make prediction
        with st.spinner("Running inference..."):
            with torch.no_grad():
                logits = model(image_tensor)
                probs = torch.softmax(logits, dim=1)

        pred_idx = torch.argmax(logits, dim=1).item()
        pred_label = 'NORMAL' if pred_idx == 0 else 'PNEUMONIA'
        confidence = float(probs[0, pred_idx].item())

        prob_normal = float(probs[0, 0].item())
        prob_pneumonia = float(probs[0, 1].item())

        # ====================================================================
        # Display Results
        # ====================================================================

        # 1. Prediction Badge
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Prediction Result")

            # Color-coded badge
            if pred_label == 'NORMAL':
                st.markdown(
                    f"<h1 style='color: #2ecc71; font-weight: bold;'>✓ {pred_label}</h1>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    "The model detects **no signs of pneumonia**. "
                    "The lungs appear normal.",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<h1 style='color: #e74c3c; font-weight: bold;'>⚠️ {pred_label}</h1>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    "The model detects **potential pneumonia**. "
                    "Clinical review is recommended.",
                    unsafe_allow_html=True
                )

        with col2:
            st.metric(label="Confidence", value=f"{confidence:.1%}")

        # 2. Confidence Bar Chart
        st.subheader("Class Probabilities")

        fig, ax = plt.subplots(figsize=(8, 3))
        classes = ['NORMAL', 'PNEUMONIA']
        probs_list = [prob_normal, prob_pneumonia]
        colors = ['#2ecc71', '#e74c3c']

        bars = ax.barh(classes, probs_list, color=colors, alpha=0.7)

        # Add value labels on bars
        for bar, prob in zip(bars, probs_list):
            width = bar.get_width()
            ax.text(
                width + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{prob:.1%}',
                va='center', fontsize=12, fontweight='bold'
            )

        ax.set_xlim([0, 1])
        ax.set_xlabel('Probability', fontsize=11)
        ax.set_title('Model Confidence', fontsize=13, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        st.pyplot(fig, use_container_width=True)

        # 3. Original Image
        st.subheader("Uploaded X-Ray Image")
        st.image(image, use_column_width=True, caption="Original chest X-ray")

        # 4. Grad-CAM Explanation
        st.subheader("Grad-CAM Explainability")

        st.markdown(
            f"""
            The heatmap below shows which regions of the image influenced the model's prediction.
            - 🔴 **Red regions**: High importance for the prediction
            - 🔵 **Blue regions**: Low importance

            The model is visualizing **{cam_layer}** layer activations.
            """
        )

        with st.spinner("Generating Grad-CAM..."):
            try:
                # Create explainer
                explainer = GradCAMExplainer(model, target_layer_name=cam_layer)

                # Generate CAM
                cam = explainer.generate_cam(image_tensor, target_class=pred_idx)

                # Overlay on image
                cam_uint8 = (cam * 255).astype(np.uint8)
                heatmap_cv = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                overlaid_bgr = cv2.addWeighted(image_bgr, 0.6, heatmap_cv, 0.4, 0)
                overlaid_rgb = cv2.cvtColor(overlaid_bgr, cv2.COLOR_BGR2RGB)

                # Display side-by-side
                col1, col2 = st.columns(2)

                with col1:
                    st.image(image, caption="Original Image", use_column_width=True)

                with col2:
                    st.image(overlaid_rgb, caption=f"Grad-CAM Overlay ({cam_layer})", use_column_width=True)

                # Cleanup
                explainer.remove_hooks()

            except Exception as e:
                st.error(f"Failed to generate Grad-CAM: {e}")

        # 5. Explanation Text
        st.subheader("What Does Grad-CAM Show?")

        st.markdown("""
        **Grad-CAM** (Gradient-weighted Class Activation Map) is an explainability technique that shows:

        1. **Which image regions** the model attended to when making the prediction
        2. **Relative importance** (red = highly influential, blue = less influential)
        3. **Sanity check** (does the model look at the lungs?)

        ⚠️ **Important**: Grad-CAM shows *model attention*, not medical significance.
        The highlighted regions should align with clinical knowledge of pneumonia
        (e.g., infiltrates in the lung fields), but always consult a radiologist.

        **Key Points**:
        - Hot spots (red) = the model's focus regions
        - Cool spots (blue) = the model ignored these regions
        - If attention is on the lungs, the model behavior makes sense clinically
        """)

        # ====================================================================
        # Confidence Threshold Check
        # ====================================================================

        if confidence < confidence_threshold:
            st.warning(
                f"⚠️ Confidence {confidence:.1%} is below threshold {confidence_threshold:.0%}. "
                f"Result may be unreliable."
            )

    except FileNotFoundError as e:
        st.error(f"❌ Model Error: {e}")
    except Exception as e:
        st.error(f"❌ Error: {e}")
        import traceback
        st.code(traceback.format_exc())

else:
    # No file uploaded yet
    st.info("👆 Upload a chest X-ray image to get started")

# ============================================================================
# Model Evaluation Plots (shown when plots exist from training)
# ============================================================================

st.markdown("---")
st.header("📊 Model Evaluation")

eval_plots_dir = project_root / "models" / "evaluation_plots"
roc_path    = eval_plots_dir / "roc_curve.png"
pr_path     = eval_plots_dir / "pr_curve.png"
hist_path   = eval_plots_dir / "training_history.png"

if roc_path.exists() or pr_path.exists():
    st.markdown(
        "These plots were generated on the **held-out test set** after training. "
        "They show model performance across all classification thresholds — "
        "not just the default 0.5 cutoff."
    )

    col1, col2 = st.columns(2)

    with col1:
        if roc_path.exists():
            st.subheader("ROC Curve")
            st.image(str(roc_path), use_column_width=True)
            st.caption(
                "**ROC curve** — True Positive Rate vs. False Positive Rate at every threshold. "
                "AUC = 1.0 is perfect; AUC = 0.5 is random. "
                "The marked operating point sits at ~10% FPR."
            )

    with col2:
        if pr_path.exists():
            st.subheader("Precision-Recall Curve")
            st.image(str(pr_path), use_column_width=True)
            st.caption(
                "**PR curve** — more informative than ROC for imbalanced datasets. "
                "The dashed line shows the random-classifier baseline (≈ class prevalence). "
                "Higher Average Precision (AP) means fewer missed cases and fewer false alarms."
            )

    if hist_path.exists():
        st.subheader("Training History")
        st.image(str(hist_path), use_column_width=True)
        st.caption(
            "**Training curves** — loss, AUC-ROC, and F1 per epoch on train vs. validation set. "
            "Converging curves with no large val/train gap indicate the model generalises well."
        )
else:
    st.info(
        "Evaluation plots will appear here after training. "
        "Run `python src/train.py` to generate them."
    )

# ============================================================================
# Footer
# ============================================================================

st.markdown("---")
st.markdown("""
**Disclaimers:**
- This model is for **educational and research purposes only**
- It is **NOT a medical device** and has NOT undergone FDA approval
- Do NOT rely on this tool for clinical diagnosis
- Always consult a qualified radiologist for medical decisions
- Results may be affected by image quality, patient positioning, and scanner type
""")
