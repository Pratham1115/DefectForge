"""
Dataset Manager — DefectForge
Handles dataset discovery, split tracking, synthetic image management
and metadata for both real and generated images.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


@dataclass
class ImageRecord:
    """Represents a single image entry in the dataset."""
    path:       str
    label:      str           # "normal" or defect type name
    is_real:    bool
    split:      str           # "train" | "val" | "test"
    category:   str           # e.g. "metal_nut"
    image_id:   str = ""
    created_at: str = ""

    def __post_init__(self):
        if not self.image_id:
            self.image_id = Path(self.path).stem
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()


class DatasetManager:
    """
    Manages real and synthetic image inventories for DefectForge.

    Parameters
    ----------
    data_root : str | Path
        Root folder containing raw/ and synthetic/ subdirectories.
    category : str
        MVTec AD product category (e.g. "metal_nut").
    """

    def __init__(
        self,
        data_root: str | Path = "data",
        category: str = "metal_nut",
    ) -> None:
        self.data_root = Path(data_root)
        self.category  = category

        self.raw_dir       = self.data_root / "raw"       / category
        self.synthetic_dir = self.data_root / "synthetic"
        self._catalog:     List[ImageRecord] = []

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def scan_dataset(self) -> Dict[str, int]:
        """
        Scan raw and synthetic directories and populate the internal catalog.

        Returns
        -------
        dict with counts: train_normal, train_defect, test_normal,
                          test_defect, synthetic_approved.
        """
        self._catalog.clear()
        counts: Dict[str, int] = {
            "train_normal":       0,
            "train_defect":       0,
            "test_normal":        0,
            "test_defect":        0,
            "synthetic_approved": 0,
        }

        # --- Training images (real, all normal for PatchCore) ---
        train_dir = self.raw_dir / "train" / "good"
        if train_dir.exists():
            for img in self._iter_images(train_dir):
                self._catalog.append(
                    ImageRecord(str(img), "normal", True, "train", self.category)
                )
                counts["train_normal"] += 1

        # --- Test images (real, normal + defective) ---
        test_dir = self.raw_dir / "test"
        if test_dir.exists():
            for cls_dir in sorted(test_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                label  = "normal" if cls_dir.name == "good" else cls_dir.name
                split  = "test"
                for img in self._iter_images(cls_dir):
                    self._catalog.append(
                        ImageRecord(str(img), label, True, split, self.category)
                    )
                    if label == "normal":
                        counts["test_normal"] += 1
                    else:
                        counts["test_defect"] += 1

        # --- Approved synthetic images ---
        approved_dir = self.synthetic_dir / "approved"
        if approved_dir.exists():
            meta_dir = self.synthetic_dir / "metadata"
            for img in self._iter_images(approved_dir):
                meta = self._load_meta(meta_dir / f"{img.stem}.json")
                label = meta.get("defect_type", "synthetic_defect")
                self._catalog.append(
                    ImageRecord(str(img), label, False, "train", self.category)
                )
                counts["synthetic_approved"] += 1

        logger.info(
            "Dataset scan complete: %s",
            {k: v for k, v in counts.items() if v > 0},
        )
        return counts

    def get_training_paths(
        self,
        include_synthetic: bool = True,
    ) -> Tuple[List[str], List[str]]:
        """
        Return (normal_paths, defect_paths) for model training.

        Parameters
        ----------
        include_synthetic : bool
            If True, approved synthetic images are mixed into defect_paths.
        """
        normal  = [r.path for r in self._catalog if r.split == "train" and r.label == "normal"]
        defects = []
        if include_synthetic:
            defects = [r.path for r in self._catalog if not r.is_real and r.split == "train"]
        return normal, defects

    def get_test_paths(self) -> Tuple[List[str], List[str]]:
        """Return (normal_paths, defect_paths) for the held-out test set."""
        normal  = [r.path for r in self._catalog if r.split == "test" and r.label == "normal"]
        defects = [r.path for r in self._catalog if r.split == "test" and r.label != "normal"]
        return normal, defects

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_statistics(self) -> Dict[str, int]:
        """Return label-level counts of all catalogued images."""
        from collections import Counter
        cnt = Counter(r.label for r in self._catalog)
        return {
            "total":              len(self._catalog),
            "real_total":         sum(1 for r in self._catalog if r.is_real),
            "synthetic_total":    sum(1 for r in self._catalog if not r.is_real),
            **dict(cnt),
        }

    def export_catalog(self, path: str | Path) -> None:
        """Save the full image catalog as a JSON lines file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for record in self._catalog:
                f.write(json.dumps(asdict(record)) + "\n")
        logger.info("Catalog exported → %s (%d records)", path, len(self._catalog))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _iter_images(directory: Path):
        for ext in SUPPORTED_EXTENSIONS:
            yield from directory.glob(f"*{ext}")

    @staticmethod
    def _load_meta(meta_path: Path) -> Dict:
        if meta_path.exists():
            return json.loads(meta_path.read_text())
        return {}
