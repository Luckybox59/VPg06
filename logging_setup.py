import logging
import os
import sys
from typing import Optional

from loguru import logger


class _InterceptHandler(logging.Handler):
    """
    Redirects stdlib logging records (from dependencies) into Loguru.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except Exception:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def setup_logging(*, level: Optional[str] = None) -> None:
    """
    Sets up Loguru as the main logger and routes stdlib logging through it.
    """
    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()

    logger.remove()
    logger.add(
        sys.stdout,
        level=lvl,
        backtrace=False,
        diagnose=False,
        enqueue=True,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )

    logging.root.handlers = [_InterceptHandler()]
    logging.root.setLevel(lvl)
    # Ensure existing named loggers propagate to root
    for name in list(logging.root.manager.loggerDict.keys()):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True

