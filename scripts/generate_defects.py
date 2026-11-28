"""
Generate Synthetic Defects — DefectForge
Batch generation script for creating synthetic defect images.

Usage
-----
  python scripts/generate_defects.py \\
    --defect_type scratch \\
    --product metal_nut \\
    --severity moderate \\
    --num_images 10 \\
    --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation import SyntheticDefectGenerator
from src.utils.logger import get_logger

logger = get_logger("generate_defects")

DEFECT_TYPES = ["scratch", "crack", "dent", "hole", "irregular"]
SEVERITIES   = ["mild", "moderate", "severe"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic defect images")
    parser.add_argument("--defect_type",  default="scratch",    choices=DEFECT_TYPES)
    parser.add_argument("--product",      default="metal nut",  help="Product category name")
    parser.add_argument("--severity",     default="moderate",   choices=SEVERITIES)
    parser.add_argument("--num_images",   type=int, default=4,  help="Images to generate")
    parser.add_argument("--steps",        type=int, default=50, help="Inference steps")
    parser.add_argument("--guidance",     type=float, default=7.5)
    parser.add_argument("--seed",         type=int, default=None)
    parser.add_argument("--base_image",   default=None,         help="Path to base product image")
    parser.add_argument("--mask",         default=None,         help="Path to defect mask")
    parser.add_argument("--lora_dir",     default="models/generation/lora_weights")
    parser.add_argument("--output_dir",   default="data/synthetic")
    parser.add_argument("--prompt",       default=None,         help="Custom prompt override")
    args = parser.parse_args()

    gen = SyntheticDefectGenerator(
        lora_weights_dir=args.lora_dir,
        output_dir=args.output_dir,
    )

    # Optional base image / mask
    base_np = None
    if args.base_image:
        import cv2
        import numpy as np
        raw = cv2.imread(args.base_image)
        if raw is not None:
            base_np = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    mask_np = None
    if args.mask:
        import cv2
        mask_np = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)

    logger.info(
        "Generating %d × '%s' defects on '%s' (severity: %s) …",
        args.num_images, args.defect_type, args.product, args.severity,
    )

    results = gen.generate(
        defect_type=args.defect_type,
        product_name=args.product,
        severity=args.severity,
        base_image=base_np,
        mask=mask_np,
        num_images=args.num_images,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        custom_prompt=args.prompt,
    )

    logger.info("Generated %d images.", len(results))
    for r in results:
        logger.info("  → %s  [status: %s]", r["image_path"], r["status"])

    print(f"\nGenerated {len(results)} image(s) in {args.output_dir}/pending/")
    print("Review them in the Streamlit dashboard under 'Dataset Management'.")


if __name__ == "__main__":
    main()
