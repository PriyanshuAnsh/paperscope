"""Where pipeline data lives. Data, models and indexes stay off the repo's small disk."""

import os
from pathlib import Path


def data_dir() -> Path:
    """`$PAPERSCOPE_DATA`, or `~/paperscope-data`; created if missing."""
    path = Path(os.environ.get("PAPERSCOPE_DATA") or Path.home() / "paperscope-data")
    path.mkdir(parents=True, exist_ok=True)
    return path
