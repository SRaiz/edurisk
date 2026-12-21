"""
Logging configuration for the EduRisk application.
"""

import logging
import sys

from edurisk.config import settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging() -> None:
    """
    Configure console logging for EduRisk modules.
    """

    logger = logging.getLogger("edurisk")
    logger.setLevel(settings.log_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)

        formatter = logging.Formatter(
            fmt=LOG_FORMAT,
            datefmt=DATE_FORMAT,
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
