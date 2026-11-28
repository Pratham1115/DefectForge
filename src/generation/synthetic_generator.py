"""
Synthetic Defect Generator — DefectForge
Wraps Stable Diffusion Inpainting (with optional LoRA weights) to generate
realistic defective product images from text prompts and optional masks.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

try:
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image as PILImage
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

from ..utils.logger import get_logger

logger = get_logger(__name__)


# Default SD Inpainting checkpoint (runwayml — no auth required)
DEFAULT_MODEL_ID = "runwayml/stable-diffusion-inpainting"

# Defect prompt templates — users can override or extend
DEFECT_PROMPT_TEMPLATES: Dict[str, str] = {
    "scratch":   "a {product} with a deep {severity} scratch on the surface, industrial defect, photorealistic",
    "crack":     "a {product} with a {severity} crack, industrial defect, close-up, photorealistic",
    "dent":      "a {product} with a visible {severity} dent, deformed metal surface, photorealistic",
    "hole":      "a {product} with a small {severity} hole, manufacturing defect, photorealistic",
    "irregular": "a {product} with surface irregularity, uneven coating, {severity} defect, photorealistic",
}

NEGATIVE_PROMPT = (
    "blurry, out of focus, cartoon, drawing, unrealistic, low quality, "
    "extra objects, watermark, text"
)


class SyntheticDefectGenerator:
    """
    Generate synthetic defective product images using SD Inpainting + LoRA.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID or local path for SD Inpainting.
    lora_weights_dir : str | Path | None
        Path to LoRA adapter weights directory, or None to skip LoRA.
    output_dir : str | Path
        Root directory for generated image storage (pending/approved/rejected).
    device : str | None
        "cuda", "mps", or "cpu".  Auto-detected if None.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        lora_weights_dir: Optional[str | Path] = None,
        output_dir: str | Path = "data/synthetic",
        device: Optional[str] = None,
    ) -> None:
        self.model_id         = model_id
        self.lora_weights_dir = Path(lora_weights_dir) if lora_weights_dir else None
        self.output_dir       = Path(output_dir)
        self.device           = device or self._auto_device()
        self._pipe: Optional[Any] = None

        # Ensure output directories exist
        for sub in ("pending", "approved", "rejected", "metadata"):
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Pipeline management
    # ------------------------------------------------------------------

    def load_pipeline(self) -> None:
        """Load the SD Inpainting pipeline (lazy — call once)."""
        if not DIFFUSERS_AVAILABLE:
            raise ImportError(
                "diffusers and torch are required. "
                "Run: pip install diffusers transformers accelerate torch"
            )

        logger.info("Loading SD Inpainting pipeline: %s …", self.model_id)
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self._pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            safety_checker=None,          # Disabled for industrial images
            requires_safety_checker=False,
        ).to(self.device)

        if self.lora_weights_dir and self.lora_weights_dir.exists():
            self._pipe.load_lora_weights(str(self.lora_weights_dir))
            logger.info("LoRA weights loaded from %s.", self.lora_weights_dir)
        else:
            logger.info("No LoRA weights — using base SD Inpainting model.")

        self._pipe.enable_attention_slicing()   # Lower VRAM usage
        logger.info("Pipeline ready on device: %s", self.device)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        defect_type: str,
        product_name: str = "metal nut",
        severity: str = "moderate",
        base_image: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        num_images: int = 4,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        seed: Optional[int] = None,
        custom_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate synthetic defect images.

        Parameters
        ----------
        defect_type : str
            One of the keys in DEFECT_PROMPT_TEMPLATES, or "custom".
        product_name : str
            Product category label used in the prompt.
        severity : str
            "mild", "moderate", or "severe".
        base_image : np.ndarray | None
            RGB uint8 source image.  If None, a blank canvas is used.
        mask : np.ndarray | None
            Grayscale uint8 mask where 255 = region to inpaint.
            If None, the whole image is used.
        num_images : int
            Number of variations to generate.
        guidance_scale : float
            Classifier-free guidance scale.
        num_inference_steps : int
            Denoising steps.
        seed : int | None
            Random seed for reproducibility.
        custom_prompt : str | None
            Fully custom prompt (overrides defect_type template).

        Returns
        -------
        list of dicts — one per generated image:
            image_id      : str (UUID)
            image_path    : Path
            metadata_path : Path
            prompt        : str
            status        : "pending"
        """
        if self._pipe is None:
            self.load_pipeline()

        prompt = custom_prompt or self._build_prompt(defect_type, product_name, severity)

        pil_image, pil_mask = self._prepare_inputs(base_image, mask)

        generator = None
        if seed is not None:
            import torch as _torch
            generator = _torch.Generator(device=self.device).manual_seed(seed)

        logger.info(
            "Generating %d image(s) | defect=%s | prompt=%r",
            num_images, defect_type, prompt,
        )

        output = self._pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=pil_image,
            mask_image=pil_mask,
            num_images_per_prompt=num_images,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=generator,
        )

        results: List[Dict[str, Any]] = []
        for pil_img in output.images:
            record = self._save_generated(
                pil_img,
                prompt=prompt,
                defect_type=defect_type,
                product_name=product_name,
                severity=severity,
                seed=seed,
            )
            results.append(record)
            logger.info("Saved generated image → %s", record["image_path"])

        return results

    # ------------------------------------------------------------------
    # Validation workflow
    # ------------------------------------------------------------------

    def approve(self, image_id: str) -> Path:
        """Move a pending image to the approved pool."""
        return self._move_image(image_id, "pending", "approved")

    def reject(self, image_id: str) -> Path:
        """Move a pending image to the rejected pool."""
        return self._move_image(image_id, "pending", "rejected")

    def list_pending(self) -> List[Path]:
        """Return paths of all pending generated images."""
        return sorted((self.output_dir / "pending").glob("*.png"))

    # ------------------------------------------------------------------
    # LoRA fine-tuning helper (fires off a training script)
    # ------------------------------------------------------------------

    def fine_tune_lora(
        self,
        train_data_dir: str | Path,
        output_dir: str | Path | None = None,
        num_train_epochs: int = 10,
        learning_rate: float = 1e-4,
    ) -> None:
        """
        Launch LoRA fine-tuning via HuggingFace diffusers train_dreambooth_lora.py.
        Runs as a subprocess so it can be monitored from the UI.
        """
        import subprocess, sys

        out = Path(output_dir) if output_dir else self.lora_weights_dir
        if out is None:
            out = Path("models/generation/lora_weights")
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "diffusers.scripts.train_dreambooth_lora",
            "--pretrained_model_name_or_path", self.model_id,
            "--instance_data_dir", str(train_data_dir),
            "--output_dir", str(out),
            "--num_train_epochs", str(num_train_epochs),
            "--learning_rate", str(learning_rate),
            "--mixed_precision", "fp16" if self.device == "cuda" else "no",
        ]
        logger.info("Starting LoRA fine-tuning…")
        subprocess.Popen(cmd)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_prompt(self, defect_type: str, product: str, severity: str) -> str:
        template = DEFECT_PROMPT_TEMPLATES.get(
            defect_type,
            "a {product} with a {severity} industrial manufacturing defect, photorealistic",
        )
        return template.format(product=product, severity=severity)

    def _prepare_inputs(
        self,
        base_image: Optional[np.ndarray],
        mask: Optional[np.ndarray],
    ):
        from PIL import Image as _PIL

        H, W = 512, 512

        if base_image is not None:
            import cv2
            img_resized = cv2.resize(base_image, (W, H))
            pil_image   = _PIL.fromarray(img_resized)
        else:
            pil_image = _PIL.new("RGB", (W, H), color=(180, 180, 180))

        if mask is not None:
            import cv2
            msk_resized = cv2.resize(mask, (W, H))
            pil_mask    = _PIL.fromarray(msk_resized)
        else:
            pil_mask = _PIL.new("L", (W, H), color=255)  # inpaint everything

        return pil_image, pil_mask

    def _save_generated(
        self,
        pil_image,
        **meta_kwargs,
    ) -> Dict[str, Any]:
        image_id   = str(uuid.uuid4())
        img_path   = self.output_dir / "pending" / f"{image_id}.png"
        meta_path  = self.output_dir / "metadata" / f"{image_id}.json"

        pil_image.save(str(img_path))

        metadata = {
            "image_id":   image_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status":     "pending",
            **meta_kwargs,
        }
        meta_path.write_text(json.dumps(metadata, indent=2))

        return {
            "image_id":      image_id,
            "image_path":    img_path,
            "metadata_path": meta_path,
            "status":        "pending",
            **meta_kwargs,
        }

    def _move_image(self, image_id: str, src: str, dst: str) -> Path:
        src_path  = self.output_dir / src / f"{image_id}.png"
        dst_path  = self.output_dir / dst / f"{image_id}.png"
        meta_path = self.output_dir / "metadata" / f"{image_id}.json"

        if not src_path.exists():
            raise FileNotFoundError(f"Image {image_id} not found in {src}/")

        src_path.rename(dst_path)

        # Update metadata status
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            meta["status"] = dst
            meta_path.write_text(json.dumps(meta, indent=2))

        logger.info("Image %s → %s", image_id, dst)
        return dst_path

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"
