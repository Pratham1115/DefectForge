"""
Compare Experiments — DefectForge
Loads baseline and augmented metrics JSON files and prints a comparison report.

Usage
-----
  python scripts/compare_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import DetectionMetrics, compare_experiments
from src.utils.logger import get_logger

logger = get_logger("compare_experiments")

BASELINE_PATH  = Path("outputs/evaluation/baseline_metrics.json")
AUGMENTED_PATH = Path("outputs/evaluation/augmented_metrics.json")
REPORT_PATH    = Path("outputs/evaluation/comparison_report.json")


def _load(path: Path) -> DetectionMetrics:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    data = json.loads(path.read_text())
    # Reconstruct minimal DetectionMetrics with precomputed values
    m = DetectionMetrics(y_true=[], y_pred=[], y_scores=[], experiment_name=data.get("experiment_name", ""))
    for k in ["accuracy", "precision", "recall", "f1", "image_auroc", "pixel_auroc", "iou"]:
        setattr(m, k, data.get(k, 0.0))
    return m


def main() -> None:
    try:
        baseline  = _load(BASELINE_PATH)
        augmented = _load(AUGMENTED_PATH)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    report = compare_experiments(baseline, augmented, output_path=REPORT_PATH)

    print("\n" + "=" * 60)
    print("  DefectForge — Experiment Comparison Report")
    print("=" * 60)
    print(f"\n{'Metric':<18} {'Baseline':>10} {'Augmented':>10} {'Delta':>10} {'Improvement':>12}")
    print("-" * 62)
    for key in ["accuracy", "precision", "recall", "f1", "image_auroc", "pixel_auroc", "iou"]:
        b = report["baseline"].get(key, 0)
        a = report["augmented"].get(key, 0)
        d = report["delta"].get(key, 0)
        p = report["improvement_pct"].get(key, 0)
        print(f"  {key:<16} {b:>10.4f} {a:>10.4f} {d:>+10.4f} {p:>+11.2f}%")

    print("\n" + "=" * 60)
    summary = report["summary"]
    print(f"  F1 improved:    {'Yes ✓' if summary['f1_improved']    else 'No'}")
    print(f"  AUROC improved: {'Yes ✓' if summary['auroc_improved'] else 'No'}")
    print(f"\n  Full report → {REPORT_PATH}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
