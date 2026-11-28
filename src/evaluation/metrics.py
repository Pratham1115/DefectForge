"""
Evaluation Metrics — DefectForge
Computes image-level and pixel-level metrics for defect detection,
and generates comparison reports between baseline and augmented models.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

try:
    from sklearn.metrics import (
        roc_auc_score,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DetectionMetrics:
    """
    Stores and computes all image-level metrics for a defect detection run.

    Parameters
    ----------
    y_true : list[int]
        Ground-truth labels (0 = normal, 1 = defective).
    y_pred : list[int]
        Predicted labels.
    y_scores : list[float]
        Anomaly scores (higher → more anomalous).
    pixel_true : list[np.ndarray] | None
        List of ground-truth binary pixel masks (H×W uint8).
    pixel_scores : list[np.ndarray] | None
        List of predicted anomaly maps (H×W float32).
    experiment_name : str
        Human-readable label for this experiment.
    """

    y_true:          List[int]
    y_pred:          List[int]
    y_scores:        List[float]
    pixel_true:      Optional[List[np.ndarray]] = field(default=None, repr=False)
    pixel_scores:    Optional[List[np.ndarray]] = field(default=None, repr=False)
    experiment_name: str = "Experiment"

    # Computed metrics — populated by compute()
    accuracy:        float = 0.0
    precision:       float = 0.0
    recall:          float = 0.0
    f1:              float = 0.0
    image_auroc:     float = 0.0
    pixel_auroc:     float = 0.0
    iou:             float = 0.0

    def compute(self) -> "DetectionMetrics":
        """Compute all metrics from stored predictions. Returns self."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required. Run: pip install scikit-learn")

        yt = np.array(self.y_true)
        yp = np.array(self.y_pred)
        ys = np.array(self.y_scores)

        self.accuracy  = float(accuracy_score(yt, yp))
        self.precision = float(precision_score(yt, yp, zero_division=0))
        self.recall    = float(recall_score(yt, yp, zero_division=0))
        self.f1        = float(f1_score(yt, yp, zero_division=0))

        if len(np.unique(yt)) > 1:
            self.image_auroc = float(roc_auc_score(yt, ys))
        else:
            self.image_auroc = 0.0
            logger.warning("Only one class present — image AUROC undefined.")

        if self.pixel_true and self.pixel_scores:
            self.pixel_auroc, self.iou = self._pixel_metrics()

        logger.info(
            "[%s] F1=%.4f | AUROC=%.4f | Prec=%.4f | Rec=%.4f",
            self.experiment_name, self.f1, self.image_auroc,
            self.precision, self.recall,
        )
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable summary (excludes raw arrays)."""
        return {
            "experiment_name": self.experiment_name,
            "accuracy":        round(self.accuracy,    4),
            "precision":       round(self.precision,   4),
            "recall":          round(self.recall,      4),
            "f1":              round(self.f1,          4),
            "image_auroc":     round(self.image_auroc, 4),
            "pixel_auroc":     round(self.pixel_auroc, 4),
            "iou":             round(self.iou,         4),
            "num_samples":     len(self.y_true),
        }

    def save(self, path: str | Path) -> None:
        """Save metrics to a JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
        logger.info("Metrics saved → %s", path)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _pixel_metrics(self):
        """Compute pixel-level AUROC and IoU across all images."""
        all_true   = np.concatenate([m.flatten() / 255 for m in self.pixel_true]).astype(int)
        all_scores = np.concatenate([s.flatten()       for s in self.pixel_scores])

        auroc = float(roc_auc_score(all_true, all_scores)) if len(np.unique(all_true)) > 1 else 0.0

        # IoU at threshold 0.5 (scores normalised)
        mn, mx = all_scores.min(), all_scores.max()
        normed  = (all_scores - mn) / (mx - mn + 1e-8)
        preds   = (normed > 0.5).astype(int)
        intersect = np.logical_and(preds, all_true).sum()
        union     = np.logical_or(preds, all_true).sum()
        iou       = float(intersect / union) if union > 0 else 0.0

        return auroc, iou


def compare_experiments(
    baseline: DetectionMetrics,
    augmented: DetectionMetrics,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Generate a side-by-side comparison report.

    Parameters
    ----------
    baseline  : DetectionMetrics — real-only experiment results.
    augmented : DetectionMetrics — real + synthetic experiment results.
    output_path : str | Path | None — save report JSON here if provided.

    Returns
    -------
    dict with keys: baseline, augmented, delta, improvement_pct
    """
    b = baseline.to_dict()
    a = augmented.to_dict()

    metric_keys = ["accuracy", "precision", "recall", "f1", "image_auroc", "pixel_auroc", "iou"]
    delta        = {k: round(a[k] - b[k], 4) for k in metric_keys}
    improve_pct  = {
        k: round((a[k] - b[k]) / (b[k] + 1e-8) * 100, 2) for k in metric_keys
    }

    report = {
        "baseline":        b,
        "augmented":       a,
        "delta":           delta,
        "improvement_pct": improve_pct,
        "summary": {
            "f1_improved":    delta["f1"] > 0,
            "auroc_improved": delta["image_auroc"] > 0,
        },
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2))
        logger.info("Comparison report saved → %s", output_path)

    return report
