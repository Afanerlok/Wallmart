import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd

logger = logging.getLogger("m5_forecast")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Логирует начало и конец этапа с длительностью."""
    logger.info("▶ %s", name)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        logger.info("✔ %s — %.1f s", name, time.perf_counter() - t0)


def log_df(name: str, df: pd.DataFrame) -> None:
    logger.info("  %s: shape=%s", name, df.shape)
