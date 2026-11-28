"""
Home Dashboard Page — DefectForge
"""
from __future__ import annotations

import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.dataset import DatasetManager


def render() -> None:
    st.title("🔩 DefectForge")
    st.subheader("AI-Powered Industrial Defect Detection & Synthetic Defect Generation")
    st.markdown("---")

    # --- Project summary ---
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
            **DefectForge** integrates two AI capabilities to solve industrial quality inspection challenges:

            | Module | Description |
            |--------|-------------|
            | 🔍 **Defect Detection** | Identify manufacturing defects using PatchCore anomaly detection |
            | 🎨 **Synthetic Generation** | Generate realistic defective images using Stable Diffusion + LoRA |

            Use the sidebar to navigate between modules.
            """,
            unsafe_allow_html=False,
        )

    with col2:
        st.info(
            """
            **Quick Start**
            1. Place MVTec AD images in `data/raw/metal_nut/`
            2. Go to **Defect Detection** to run inference
            3. Go to **Synthetic Generation** to create new defect images
            4. Review results in **Model Evaluation**
            """
        )

    st.markdown("---")

    # --- Dataset statistics ---
    st.subheader("📊 Dataset Overview")
    dm = DatasetManager(data_root="data", category="metal_nut")
    try:
        counts = dm.scan_dataset()
        stats  = dm.get_statistics()

        col_a, col_b, col_c, col_d, col_e = st.columns(5)
        col_a.metric("Train (Normal)", counts.get("train_normal", 0))
        col_b.metric("Test (Normal)",  counts.get("test_normal", 0))
        col_c.metric("Test (Defect)",  counts.get("test_defect", 0))
        col_d.metric("Synthetic (Approved)", counts.get("synthetic_approved", 0))
        col_e.metric("Total Images", stats.get("total", 0))
    except Exception as exc:
        st.warning(f"Could not load dataset statistics: {exc}")

    st.markdown("---")

    # --- System status ---
    st.subheader("⚙️ System Status")
    col_s1, col_s2, col_s3 = st.columns(3)

    with col_s1:
        try:
            import torch
            device = "CUDA ✅" if torch.cuda.is_available() else "CPU ⚠️"
        except ImportError:
            device = "PyTorch not installed ❌"
        st.info(f"**PyTorch Device:** {device}")

    with col_s2:
        try:
            import anomalib
            st.success("**Anomalib:** Installed ✅")
        except ImportError:
            st.error("**Anomalib:** Not installed ❌")

    with col_s3:
        try:
            import diffusers
            st.success("**Diffusers:** Installed ✅")
        except ImportError:
            st.error("**Diffusers:** Not installed ❌")

    # Check for model checkpoints
    detection_ckpt = list(Path("models/detection/patchcore").glob("**/*.ckpt"))
    lora_weights   = list(Path("models/generation/lora_weights").glob("*.safetensors"))

    col_m1, col_m2 = st.columns(2)
    col_m1.metric(
        "Detection Checkpoints",
        len(detection_ckpt),
        help="PatchCore .ckpt files in models/detection/patchcore/",
    )
    col_m2.metric(
        "LoRA Weight Files",
        len(lora_weights),
        help=".safetensors files in models/generation/lora_weights/",
    )

    st.markdown("---")
    st.caption(
        "DefectForge v1.0 · Academic Project · AI & ML · November 2026"
    )
