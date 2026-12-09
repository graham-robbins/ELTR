"""
Logging setup: one ``eltr`` logger writing to stdout and to the configured log file.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.utils.config import ELTRConfig, get_config


def setup_logging(config: ELTRConfig | None = None) -> logging.Logger:
    """
    Configure the ``eltr`` logger from ``config.logging``.

    Existing handlers on the logger are removed, so repeated calls do not
    duplicate output. The log file's directory is created if needed.

    Parameters
    ----------
    config : ELTRConfig | None
        Configuration; ``get_config()`` if None.

    Returns
    -------
    logging.Logger
        The ``eltr`` logger.
    """
    if config is None:
        config = get_config()

    log_config = config.logging

    log_file = Path(log_config.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, log_config.level.upper(), logging.INFO)

    root_logger = logging.getLogger("eltr")
    root_logger.setLevel(level)

    root_logger.handlers.clear()

    formatter = logging.Formatter(log_config.format)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Return the ``eltr.<name>`` child logger.

    Parameters
    ----------
    name : str
        Logger name below ``eltr``, e.g. ``"ingest"``.

    Returns
    -------
    logging.Logger
        The child logger.
    """
    return logging.getLogger(f"eltr.{name}")
