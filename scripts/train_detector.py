"""
Train PatchCore — DefectForge
Trains the anomaly detection model and saves evaluation metrics.

Usage
-----
  # Baseline (real images only)
  python scripts/train_detector.py --config experiments/configs/patchcore_baseline.yaml

  # Augmented (real + synthetic)
  python scripts/train_detector.py --config experiments/configs/patchcore_augmented.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("train_detector")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PatchCore defect detector")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp_name  = cfg["experiment"]["name"]
    data_cfg  = cfg["data"]
    model_cfg = cfg["model"]
    eval_cfg  = cfg["evaluation"]

    logger.info("Starting experiment: %s", exp_name)

    # --- Dataset ---
    try:
        from src.dataset import DatasetManager
        dm = DatasetManager(data_root="data", category=data_cfg["category"])
        counts = dm.scan_dataset()
        logger.info("Dataset scan: %s", counts)
    except Exception as e:
        logger.error("Dataset error: %s", e)
        sys.exit(1)

    # --- Build Anomalib datamodule ---
    try:
        try:
            from anomalib.data import MVTecAD as MVTecDataModule
            _anomalib_v2 = True
        except ImportError:
            from anomalib.data import MVTec as MVTecDataModule
            _anomalib_v2 = False
    except ImportError as exc:
        logger.error("anomalib is not installed (%s). Run: pip install anomalib", exc)
        sys.exit(1)

    num_workers = 0 if sys.platform == "win32" else 4
    dm_kwargs = {
        "root": str(Path("data/raw")),
        "category": data_cfg["category"],
        "train_batch_size": 32,
        "eval_batch_size": 32,
        "num_workers": num_workers,
    }
    if not _anomalib_v2:
        dm_kwargs["image_size"] = tuple(data_cfg["image_size"])
    datamodule = MVTecDataModule(**dm_kwargs)

    # --- Train ---
    from src.detection import PatchCoreDetector
    detector = PatchCoreDetector(
        backbone=model_cfg["backbone"],
        layers=model_cfg["layers"],
        coreset_sampling_ratio=model_cfg["coreset_sampling_ratio"],
        num_neighbours=model_cfg["num_neighbours"],
        image_size=tuple(data_cfg["image_size"]),
        model_save_dir=f"models/detection/patchcore/{exp_name}",
    )
    detector.train(datamodule, max_epochs=cfg["training"]["max_epochs"])
    logger.info("Training complete.")

    # --- Evaluate ---
    Path(eval_cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    test_results = detector.test(datamodule)
    logger.info("Evaluation metrics: %s", test_results)

    metrics_file = eval_cfg.get("metrics_file")
    if metrics_file and test_results:
        raw = test_results[0]
        summary = {
            "experiment_name": exp_name,
            "accuracy": round(float(raw.get("image_Accuracy", raw.get("accuracy", 0.0))), 4),
            "precision": round(float(raw.get("image_Precision", raw.get("precision", 0.0))), 4),
            "recall": round(float(raw.get("image_Recall", raw.get("recall", 0.0))), 4),
            "f1": round(float(raw.get("image_F1Score", raw.get("f1", 0.0))), 4),
            "image_auroc": round(float(raw.get("image_AUROC", raw.get("image_auroc", 0.0))), 4),
            "pixel_auroc": round(float(raw.get("pixel_AUROC", raw.get("pixel_auroc", 0.0))), 4),
            "iou": round(float(raw.get("pixel_F1Score", raw.get("iou", 0.0))), 4),
            "raw_metrics": {k: float(v) for k, v in raw.items()},
        }
        Path(metrics_file).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_file).write_text(json.dumps(summary, indent=2))
        logger.info("Saved evaluation metrics → %s", metrics_file)

    logger.info("Experiment '%s' finished. Outputs at %s", exp_name, eval_cfg["output_dir"])


if __name__ == "__main__":
    main()
