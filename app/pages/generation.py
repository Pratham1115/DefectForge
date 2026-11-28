"""
Synthetic Defect Generation Page — DefectForge
Allows users to generate realistic defective product images
using Stable Diffusion Inpainting with optional LoRA fine-tuning.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.generation import SyntheticDefectGenerator
from src.utils.logger import get_logger

logger = get_logger(__name__)

CATEGORIES   = ["metal_nut", "bottle", "screw", "wood", "carpet"]
DEFECT_TYPES = ["scratch", "crack", "dent", "hole", "irregular"]
SEVERITIES   = ["mild", "moderate", "severe"]


def render() -> None:
    st.title("🎨 Synthetic Defect Generation")
    st.markdown("Generate realistic synthetic defective product images using Generative AI.")
    st.markdown("---")

    col_left, col_right = st.columns([1, 2])

    # ------------------------------------------------------------------
    # Left panel — generation controls
    # ------------------------------------------------------------------
    with col_left:
        st.subheader("Generation Settings")

        category    = st.selectbox("Product Category", CATEGORIES)
        defect_type = st.selectbox("Defect Type", DEFECT_TYPES)
        severity    = st.selectbox("Severity", SEVERITIES, index=1)

        st.markdown("**Custom Prompt (optional)**")
        custom_prompt = st.text_area(
            "Override the auto-generated prompt",
            placeholder="Leave blank to use the template prompt",
            height=80,
        )

        num_images = st.slider("Number of Images", 1, 8, 4)
        steps      = st.slider("Inference Steps", 20, 100, 50, step=5)
        guidance   = st.slider("Guidance Scale", 1.0, 20.0, 7.5, step=0.5)
        seed_input = st.number_input("Seed (-1 = random)", value=-1, step=1)
        seed       = None if seed_input == -1 else int(seed_input)

        st.markdown("---")
        st.markdown("**Optional Inputs**")
        base_img_upload = st.file_uploader(
            "Base product image (optional)",
            type=["png", "jpg", "jpeg"],
            key="gen_base",
        )
        mask_upload = st.file_uploader(
            "Defect location mask (optional, white = inpaint region)",
            type=["png", "jpg", "jpeg"],
            key="gen_mask",
        )

        generate_btn = st.button("🎨 Generate Defects", type="primary", use_container_width=True)

    # ------------------------------------------------------------------
    # Right panel — results and validation
    # ------------------------------------------------------------------
    with col_right:
        st.subheader("Generated Images")

        if not generate_btn:
            st.info(
                "Configure generation settings on the left and click **Generate Defects**."
            )
            _show_pending_images()
            return

        # Prepare optional inputs
        base_np = None
        if base_img_upload:
            base_np = np.array(PILImage.open(base_img_upload).convert("RGB"))

        mask_np = None
        if mask_upload:
            mask_np = np.array(PILImage.open(mask_upload).convert("L"))

        prompt_text = custom_prompt.strip() or None

        with st.spinner(f"Generating {num_images} synthetic image(s)…  This may take a few minutes."):
            results = _generate(
                defect_type=defect_type,
                product_name=category,
                severity=severity,
                base_image=base_np,
                mask=mask_np,
                num_images=num_images,
                steps=steps,
                guidance=guidance,
                seed=seed,
                custom_prompt=prompt_text,
            )

        if not results:
            st.error("Generation failed. Check logs for details.")
            return

        st.success(f"✅ Generated {len(results)} image(s).")
        st.markdown("**Review and approve or reject each image before adding to the training set.**")

        _display_results(results)
        _show_pending_images()


def _generate(
    defect_type, product_name, severity,
    base_image, mask, num_images, steps, guidance, seed, custom_prompt,
) -> list:
    gen = SyntheticDefectGenerator(
        output_dir="data/synthetic",
        lora_weights_dir="models/generation/lora_weights",
    )
    try:
        return gen.generate(
            defect_type=defect_type,
            product_name=product_name,
            severity=severity,
            base_image=base_image,
            mask=mask,
            num_images=num_images,
            num_inference_steps=steps,
            guidance_scale=guidance,
            seed=seed,
            custom_prompt=custom_prompt,
        )
    except ImportError as e:
        st.error(
            f"**Diffusers not installed.**  Run `pip install diffusers transformers accelerate` and restart.\n\n`{e}`"
        )
        return []
    except Exception as e:
        logger.exception("Generation failed")
        st.error(f"Generation error: {e}")
        return []


def _display_results(results: list) -> None:
    gen = SyntheticDefectGenerator(output_dir="data/synthetic")
    cols = st.columns(min(len(results), 4))
    for idx, record in enumerate(results):
        c = cols[idx % len(cols)]
        img_path = Path(record["image_path"])
        if img_path.exists():
            img = PILImage.open(img_path)
            c.image(img, caption=f"ID: {record['image_id'][:8]}…", use_column_width=True)
            col_a, col_b = c.columns(2)
            if col_a.button("✅ Approve", key=f"approve_{record['image_id']}"):
                try:
                    gen.approve(record["image_id"])
                    col_a.success("Approved")
                except Exception as e:
                    col_a.error(str(e))
            if col_b.button("❌ Reject", key=f"reject_{record['image_id']}"):
                try:
                    gen.reject(record["image_id"])
                    col_b.warning("Rejected")
                except Exception as e:
                    col_b.error(str(e))


def _show_pending_images() -> None:
    gen      = SyntheticDefectGenerator(output_dir="data/synthetic")
    pending  = gen.list_pending()
    if not pending:
        return

    st.markdown("---")
    st.subheader(f"Pending Images ({len(pending)})")
    cols = st.columns(min(len(pending), 4))
    for idx, img_path in enumerate(pending[:8]):
        c = cols[idx % len(cols)]
        img = PILImage.open(img_path)
        c.image(img, caption=img_path.stem[:12], use_column_width=True)
        col_a, col_b = c.columns(2)
        if col_a.button("✅", key=f"pend_approve_{img_path.stem}"):
            gen.approve(img_path.stem)
            st.rerun()
        if col_b.button("❌", key=f"pend_reject_{img_path.stem}"):
            gen.reject(img_path.stem)
            st.rerun()
