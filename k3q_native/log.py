from __future__ import annotations

import logging


LOGGER_NAME = "k3q"
logger = logging.getLogger(LOGGER_NAME)


def configure_logging(level: int = logging.WARNING) -> logging.Logger:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
