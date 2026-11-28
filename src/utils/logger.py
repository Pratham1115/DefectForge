"""Centralised logging setup for DefectForge."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Return a module-level logger with both console and file handlers.

    Parameters
    ----------
    name : str
        Logger name (typically __name__ of the calling module).
    level : int
        Logging level (default INFO).
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger        # Already configured — avoid duplicate handlers

    logger.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(_formatter)
    logger.addHandler(ch)

    # File handler (rotated daily)
    from logging.handlers import TimedRotatingFileHandler
    fh = TimedRotatingFileHandler(
        LOG_DIR / "defectforge.log",
        when="midnight",
        backupCount=7,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(_formatter)
    logger.addHandler(fh)

    logger.propagate = False
    return logger
