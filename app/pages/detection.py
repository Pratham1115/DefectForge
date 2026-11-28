"""
Defect Detection Page — DefectForge
Allows users to upload an image, run PatchCore inference,
and visualise heatmaps and anomaly scores.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing import ImageProcessor
from src.utils.logger import get_logger

logger = get_logger(__name__)

CATEGORIES = ["metal_nut", "bottle", "screw", "wood", "carpet"]


def render() -> None:
    st.title("🔍 Defect Detection")
    st.markdown("Upload an industrial product image to detect manufacturing defects.")
    st.markdown("---")

    col_left, col_right = st.columns([1, 2])

    # ------------------------------------------------------------------
    # Left panel — controls
    # ------------------------------------------------------------------
    with col_left:
        st.subheader("Settings")

        category = st.selectbox("Product Category", CATEGORIES, index=0)
        st.markdown("**Upload Image**")
        uploaded = st.file_uploader(
            "Choose an industrial product image",
            type=["png", "jpg", "jpeg", "bmp"],
            key="detection_upload",
        )

        threshold = st.slider(
            "Anomaly Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Scores above this value are classified as defective.",
        )
        heatmap_alpha = st.slider(
            "Heatmap Overlay Alpha",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )

        run_btn = st.button("🔍 Run Detection", type="primary", use_container_width=True)

    # ------------------------------------------------------------------
    # Right panel — results
    # ------------------------------------------------------------------
    with col_right:
        if uploaded is None:
            st.info("👆 Upload a product image and click **Run Detection** to begin.")
            return

        # Load and display the original image
        pil_img  = PILImage.open(uploaded).convert("RGB")
        np_image = np.array(pil_img)
        st.subheader("Original Image")
        st.image(pil_img, caption=uploaded.name, use_column_width=True)

        if not run_btn:
            return

        st.markdown("---")
        with st.spinner("Running PatchCore inference…"):
            result = _run_inference(np_image, category, threshold, heatmap_alpha)

        # --- Prediction badge ---
        if result.get("error"):
            st.error(f"⚠️ {result['error']}")
            return

        prediction = result["prediction"]
        score      = result["anomaly_score"]

        if prediction == "Defective":
            st.error(f"### ⚠️ {prediction}  —  Anomaly Score: {score:.4f}")
        else:
            st.success(f"### ✅ {prediction}  —  Anomaly Score: {score:.4f}")

        st.progress(min(score, 1.0))

        # --- Heatmap ---
        if result.get("heatmap") is not None:
            st.subheader("Anomaly Heatmap")
            st.image(result["heatmap"], caption="Defect localisation overlay", use_column_width=True)

        # --- Save output ---
        out_dir = Path("outputs/detections")
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = ImageProcessor()
        try:
            proc.save(result["heatmap"], out_dir / f"{Path(uploaded.name).stem}_heatmap.png")
            st.caption(f"Heatmap saved to `outputs/detections/`")
        except Exception:
            pass


# ------------------------------------------------------------------
# Inference wrapper (gracefully degrades without anomalib)
# ------------------------------------------------------------------

def _run_inference(image: np.ndarray, category: str, threshold: float, alpha: float) -> dict:
    """Attempt real PatchCore inference; fall back to mock if anomalib unavailable."""
    try:
        from src.detection import PatchCoreDetector

        ckpt_dir = Path(f"models/detection/patchcore")
        ckpts    = list(ckpt_dir.glob("**/*.ckpt"))
        if not ckpts:
            raise FileNotFoundError("No checkpoint found — train the model first.")

        detector = PatchCoreDetector()
        detector.load_checkpoint(ckpts[0])
        result = detector.predict(image)
        result["prediction"] = "Defective" if result["anomaly_score"] >= threshold else "Normal"
        return result

    except ImportError:
        return _mock_inference(image, threshold, alpha)
    except FileNotFoundError as exc:
        # Model not trained yet — show a friendly demo result
        st.warning(str(exc) + "  Showing demo result.")
        return _mock_inference(image, threshold, alpha)
    except Exception as exc:
        logger.exception("Inference error")
        return {"error": str(exc)}


def _mock_inference(image: np.ndarray, threshold: float, alpha: float) -> dict:
    """
    Deterministic mock used when anomalib is unavailable or no checkpoint exists.
    Generates a Gaussian anomaly blob for demonstration.
    """
    from src.preprocessing import ImageProcessor
    import cv2

    H, W = 256, 256
    amap = np.zeros((H, W), dtype=np.float32)
    cy, cx = H // 2, W // 2
    for y in range(H):
        for x in range(W):
            d = ((y - cy) ** 2 + (x - cx) ** 2) ** 0.5
            amap[y, x] = np.exp(-d / 40)

    score = float(amap.max())
    proc  = ImageProcessor(target_size=(W, H))
    heatmap = proc.postprocess_heatmap(amap, image, alpha=alpha)

    return {
        "is_anomalous":  score >= threshold,
        "anomaly_score": score,
        "anomaly_map":   amap,
        "heatmap":       heatmap,
        "prediction":    "Defective" if score >= threshold else "Normal",
    }
