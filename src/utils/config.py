"""
Configuration loader — DefectForge
Reads YAML config files and merges them with environment-variable overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


def load_config(path: str | Path) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Environment variables of the form DEFECTFORGE_<SECTION>_<KEY>
    override corresponding nested values (case-insensitive matching).

    Parameters
    ----------
    path : str | Path
        Path to the YAML file.

    Returns
    -------
    dict
        Merged configuration dictionary.
    """
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML is required. Run: pip install pyyaml")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = yaml.safe_load(f) or {}

    # Apply environment overrides
    prefix = "DEFECTFORGE_"
    for key, value in os.environ.items():
        if key.upper().startswith(prefix):
            parts = key[len(prefix):].lower().split("_", 1)
            if len(parts) == 2:
                section, subkey = parts
                if section in config and isinstance(config[section], dict):
                    config[section][subkey] = value

    return config


def get_default_config() -> Dict[str, Any]:
    """Return sensible defaults for a fresh DefectForge installation."""
    return {
        "app": {
            "title":    "DefectForge",
            "version":  "1.0.0",
            "debug":    False,
        },
        "data": {
            "root":     "data",
            "category": "metal_nut",
        },
        "detection": {
            "backbone":               "wide_resnet50_2",
            "layers":                 ["layer2", "layer3"],
            "coreset_sampling_ratio": 0.1,
            "num_neighbours":         9,
            "image_size":             [256, 256],
            "threshold":              0.5,
        },
        "generation": {
            "model_id":              "runwayml/stable-diffusion-inpainting",
            "lora_weights_dir":      "models/generation/lora_weights",
            "num_inference_steps":   50,
            "guidance_scale":        7.5,
            "output_dir":            "data/synthetic",
        },
        "evaluation": {
            "output_dir": "outputs/evaluation",
        },
        "paths": {
            "models":  "models",
            "outputs": "outputs",
            "logs":    "logs",
        },
    }
