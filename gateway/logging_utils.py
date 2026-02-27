"""JSONL request logger for the gateway."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_jsonl(log_path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record (one line) to the JSONL log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
