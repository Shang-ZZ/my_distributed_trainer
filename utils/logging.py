import logging
import os
import sys
from typing import Optional


def setup_logger(
    name: str = "trainer",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    rank: int = 0,
) -> logging.Logger:
    """
    Create a logger that only writes on rank 0 to avoid duplicate output
    in distributed runs.
    """
    logger = logging.getLogger(name)

    if rank != 0:
        logger.setLevel(logging.WARNING)
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(fmt)
            logger.addHandler(fh)

    logger.propagate = False
    return logger
