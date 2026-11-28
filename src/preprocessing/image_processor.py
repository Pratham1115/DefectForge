"""
Image Preprocessing Module — DefectForge
Handles all OpenCV-based image loading, resizing, normalization
and augmentation operations required by both detection and generation pipelines.
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


# MVTec AD standard: 224×224 or 256×256 centre-crop
DEFAULT_SIZE: Tuple[int, int] = (256, 256)

# ImageNet stats used by most torchvision/anomalib models
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageProcessor:
    """
    Wraps all image pre- and post-processing steps used across DefectForge.

    Attributes
    ----------
    target_size : Tuple[int, int]
        (width, height) to which every image is resized before inference.
    normalize : bool
        Whether to apply ImageNet mean/std normalization.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = DEFAULT_SIZE,
        normalize: bool = True,
    ) -> None:
        self.target_size = target_size
        self.normalize   = normalize

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: str | Path) -> np.ndarray:
        """Load an image from *path* as an RGB uint8 array."""
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not load image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline:
        resize → (optional) normalize → HWC float32 array.

        Parameters
        ----------
        image : np.ndarray
            Input RGB image, any size, uint8.

        Returns
        -------
        np.ndarray
            Float32 HWC array, values in [0, 1] or ImageNet-normalized.
        """
        img = self._resize(image)
        img = img.astype(np.float32) / 255.0
        if self.normalize:
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img

    def load_and_preprocess(self, path: str | Path) -> np.ndarray:
        """Convenience: load from disk and preprocess in one call."""
        return self.preprocess(self.load(path))

    def postprocess_heatmap(
        self,
        anomaly_map: np.ndarray,
        original_image: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Overlay a normalised [0, 1] anomaly heatmap on the original image.

        Parameters
        ----------
        anomaly_map : np.ndarray
            2-D float array of shape (H, W).
        original_image : np.ndarray
            RGB uint8 array of any size.
        alpha : float
            Blending weight for the heatmap overlay.

        Returns
        -------
        np.ndarray
            RGB uint8 blended overlay.
        """
        heatmap = self._normalize_map(anomaly_map)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        resized_orig  = cv2.resize(original_image, self.target_size)
        heatmap_color = cv2.resize(heatmap_color,  self.target_size)
        blended = cv2.addWeighted(resized_orig, 1 - alpha, heatmap_color, alpha, 0)
        return blended

    def load_mask(self, path: str | Path) -> np.ndarray:
        """Load a binary mask (ground-truth or user-drawn) as uint8."""
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not load mask: {path}")
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return binary

    def create_empty_mask(
        self,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> np.ndarray:
        """Return a blank (all-zero) uint8 mask of the target size."""
        h = height or self.target_size[1]
        w = width  or self.target_size[0]
        return np.zeros((h, w), dtype=np.uint8)

    def save(self, image: np.ndarray, path: str | Path) -> None:
        """Save an RGB uint8 image to *path* (parent dirs created)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_LANCZOS4)

    @staticmethod
    def _normalize_map(anomaly_map: np.ndarray) -> np.ndarray:
        """Scale anomaly map to uint8 [0, 255]."""
        mn, mx = anomaly_map.min(), anomaly_map.max()
        if mx - mn < 1e-8:
            return np.zeros_like(anomaly_map, dtype=np.uint8)
        normed = (anomaly_map - mn) / (mx - mn)
        return (normed * 255).astype(np.uint8)
