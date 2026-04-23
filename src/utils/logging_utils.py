from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_records_to_csv(records: Iterable[dict], path: str | Path) -> None:
    ensure_parent_dir(path)
    pd.DataFrame(records).to_csv(path, index=False)
