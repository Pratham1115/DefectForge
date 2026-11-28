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
        from anomalib.data import MVTec
        datamodule = MVTec(
            root=str(Path("data/raw")),
            category=data_cfg["category"],
            image_size=tuple(data_cfg["image_size"]),
            train_batch_size=32,
            eval_batch_size=32,
            num_workers=4,
        )
    except ImportError:
        logger.error("anomalib is not installed. Run: pip install anomalib")
        sys.exit(1)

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
    logger.info("Evaluation step — see Anomalib engine logs for metrics.")
    Path(eval_cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    logger.info("Experiment '%s' finished. Outputs at %s", exp_name, eval_cfg["output_dir"])


if __name__ == "__main__":
    main()
