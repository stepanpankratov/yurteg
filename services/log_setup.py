"""Write application diagnostics to a rotating local file."""

import logging
import logging.handlers
from pathlib import Path

_LOG_DIR = Path.home() / ".yurteg" / "logs"
_LOG_FILE = _LOG_DIR / "yurteg.log"
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging() -> None:
    root = logging.getLogger()
    if any(
        isinstance(handler, logging.handlers.RotatingFileHandler)
        and handler.baseFilename == str(_LOG_FILE)
        for handler in root.handlers
    ):
        return

    _LOG_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        _LOG_FILE, maxBytes=5_242_880, backupCount=3, encoding="utf-8"
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.setLevel(logging.INFO)
    root.addHandler(handler)
