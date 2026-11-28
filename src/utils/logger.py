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

_shared_file_handler: logging.Handler | None = None


def _get_shared_file_handler(level: int) -> logging.Handler:
    """Return a single shared file handler so Windows log rotation never locks across modules."""
    global _shared_file_handler
    if _shared_file_handler is None:
        from logging.handlers import TimedRotatingFileHandler
        _shared_file_handler = TimedRotatingFileHandler(
            LOG_DIR / "defectforge.log",
            when="midnight",
            backupCount=7,
            encoding="utf-8",
            delay=True,
        )
        _shared_file_handler.setLevel(level)
        _shared_file_handler.setFormatter(_formatter)
    return _shared_file_handler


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

    # Shared file handler (rotated daily)
    logger.addHandler(_get_shared_file_handler(level))

    logger.propagate = False
    return logger
