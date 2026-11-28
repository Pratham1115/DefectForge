"""
Setup Dataset — DefectForge
Quick utility to verify that the MVTec AD dataset is in place
and print a summary of what was found.

Usage
-----
  python scripts/setup_dataset.py --category metal_nut
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import DatasetManager
from src.utils.logger import get_logger

logger = get_logger("setup_dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dataset setup")
    parser.add_argument("--category", default="metal_nut", help="MVTec AD category")
    parser.add_argument("--data_root", default="data",     help="Root data directory")
    args = parser.parse_args()

    dm = DatasetManager(data_root=args.data_root, category=args.category)

    print(f"\nScanning dataset for category: {args.category}")
    print(f"Data root: {Path(args.data_root).resolve()}\n")

    counts = dm.scan_dataset()
    stats  = dm.get_statistics()

    print(f"{'Directory':<30} {'Count':>8}")
    print("-" * 40)
    for key, val in counts.items():
        print(f"  {key:<28} {val:>8}")
    print("-" * 40)
    print(f"  {'Total':<28} {stats['total']:>8}\n")

    if counts.get("train_normal", 0) == 0:
        print(
            "⚠️  No training images found.\n"
            f"   Download MVTec AD from https://www.mvtec.com/research-teaching/datasets/mvtec-ad\n"
            f"   and place images in: data/raw/{args.category}/\n"
        )
    else:
        print("✅ Dataset looks good. You can now run training.")


if __name__ == "__main__":
    main()
