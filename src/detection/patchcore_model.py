"""
PatchCore Defect Detection — DefectForge
Thin wrapper around Anomalib's PatchCore implementation.

Usage
-----
detector = PatchCoreDetector(config_path="experiments/configs/patchcore.yaml")
detector.train(datamodule)
result = detector.predict(image_path)
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Any

try:
    import inspect
    from anomalib.models import Patchcore
    try:
        from anomalib.data import MVTecAD as MVTec
    except ImportError:
        from anomalib.data import MVTec
    from anomalib.engine import Engine
    ANOMALIB_AVAILABLE = True
except ImportError:
    ANOMALIB_AVAILABLE = False

from ..preprocessing import ImageProcessor
from ..utils.logger import get_logger

logger = get_logger(__name__)


class PatchCoreDetector:
    """
    Wraps Anomalib's PatchCore for straightforward training and inference.

    Parameters
    ----------
    backbone : str
        Torchvision feature-extraction backbone (e.g. "wide_resnet50_2").
    layers : list[str]
        Feature layers to extract from the backbone.
    coreset_sampling_ratio : float
        Fraction of patch features kept in the memory bank.
    num_neighbours : int
        k-NN neighbours used during inference scoring.
    image_size : tuple[int, int]
        (height, width) fed to the model.
    model_save_dir : str | Path
        Directory for checkpoint storage.
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: list[str] | None = None,
        coreset_sampling_ratio: float = 0.1,
        num_neighbours: int = 9,
        image_size: tuple[int, int] = (256, 256),
        model_save_dir: str | Path = "models/detection/patchcore",
    ) -> None:
        if not ANOMALIB_AVAILABLE:
            logger.warning(
                "anomalib is not installed. Install it with: pip install anomalib"
            )

        self.backbone               = backbone
        self.layers                 = layers or ["layer2", "layer3"]
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.num_neighbours         = num_neighbours
        self.image_size             = image_size
        self.model_save_dir         = Path(model_save_dir)
        self.model_save_dir.mkdir(parents=True, exist_ok=True)

        self._model: Optional[Any] = None
        self._engine: Optional[Any] = None
        self._processor = ImageProcessor(target_size=image_size)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def build_model(self) -> None:
        """Instantiate the PatchCore model (call before train/predict)."""
        if not ANOMALIB_AVAILABLE:
            raise RuntimeError("anomalib is required. Run: pip install anomalib")

        init_params = inspect.signature(Patchcore.__init__).parameters
        kwargs: Dict[str, Any] = {
            "backbone": self.backbone,
            "layers": self.layers,
            "coreset_sampling_ratio": self.coreset_sampling_ratio,
        }
        if "num_neighbors" in init_params:
            kwargs["num_neighbors"] = self.num_neighbours
        else:
            kwargs["num_neighbours"] = self.num_neighbours

        if "pre_processor" in init_params and hasattr(Patchcore, "configure_pre_processor"):
            kwargs["pre_processor"] = Patchcore.configure_pre_processor(
                image_size=self.image_size
            )

        self._model = Patchcore(**kwargs)
        logger.info("PatchCore model instantiated (backbone=%s).", self.backbone)

    def train(self, datamodule: Any, max_epochs: int = 1) -> None:
        """
        Train PatchCore on *datamodule*.
        PatchCore is a one-epoch, training-free memory-bank approach,
        so max_epochs=1 is standard.
        """
        if self._model is None:
            self.build_model()

        self._engine = Engine(
            default_root_dir=str(self.model_save_dir),
            max_epochs=max_epochs,
        )
        self._engine.fit(model=self._model, datamodule=datamodule)
        logger.info("PatchCore training complete.")

    def test(self, datamodule: Any) -> list[dict[str, Any]]:
        """Evaluate the trained PatchCore model on *datamodule*."""
        if self._model is None or self._engine is None:
            raise RuntimeError("Model not trained. Call train() or load_checkpoint().")
        return self._engine.test(model=self._model, datamodule=datamodule)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, image: np.ndarray | str | Path) -> Dict[str, Any]:
        """
        Run inference on a single image.

        Parameters
        ----------
        image : np.ndarray | str | Path
            RGB uint8 numpy array **or** path to an image file.

        Returns
        -------
        dict with keys:
            is_anomalous  : bool
            anomaly_score : float   (higher → more anomalous)
            anomaly_map   : np.ndarray  (H×W float32 pixel-level scores)
            heatmap       : np.ndarray  (H×W×3 uint8 coloured overlay)
            prediction    : str     ("Defective" | "Normal")
        """
        if self._model is None:
            raise RuntimeError("Model not trained. Call train() or load_checkpoint().")

        # Load from path if necessary
        if not isinstance(image, np.ndarray):
            image = self._processor.load(image)

        import cv2
        import torch

        resized = cv2.resize(image, self.image_size)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        device = next(self._model.parameters()).device
        self._model.eval()
        with torch.no_grad():
            pred = self._model(tensor.to(device))

        score = float(pred.pred_score.squeeze().cpu().item())
        amap = pred.anomaly_map.squeeze().cpu().numpy()
        is_anom = bool(pred.pred_label.squeeze().cpu().item())

        heatmap = self._processor.postprocess_heatmap(amap, image)

        return {
            "is_anomalous":  is_anom,
            "anomaly_score": score,
            "anomaly_map":   amap,
            "heatmap":       heatmap,
            "prediction":    "Defective" if is_anom else "Normal",
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        """Resume from a saved Anomalib Lightning checkpoint."""
        if not ANOMALIB_AVAILABLE:
            raise RuntimeError("anomalib is required.")
        if hasattr(Patchcore, "load_from_checkpoint"):
            self._model = Patchcore.load_from_checkpoint(str(ckpt_path))
        else:
            self.build_model()
        self._engine = Engine(default_root_dir=str(self.model_save_dir))
        logger.info("Checkpoint loaded from %s.", ckpt_path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _single_image_loader(self, image: np.ndarray):
        """
        Return a minimal DataLoader wrapping a single numpy image.
        This is a lightweight bridge; the full Anomalib DataModule is
        used during training.
        """
        import torch
        from torch.utils.data import DataLoader, Dataset

        class _SingleImageDataset(Dataset):
            def __init__(self, img, size):
                self.img  = img
                self.size = size

            def __len__(self):
                return 1

            def __getitem__(self, _):
                import cv2
                resized = cv2.resize(self.img, self.size)
                tensor  = torch.from_numpy(resized.astype(np.float32) / 255.0)
                tensor  = tensor.permute(2, 0, 1)  # HWC → CHW
                return {"image": tensor, "label": torch.tensor(0)}

        ds = _SingleImageDataset(image, self.image_size)
        return DataLoader(ds, batch_size=1)
