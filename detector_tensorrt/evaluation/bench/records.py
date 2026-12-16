"""Result files: one summary CSV per experiment type, appended run after run."""

from __future__ import annotations

import csv
import json
import platform
import socket
from datetime import datetime
from pathlib import Path

import torch


def append_row(path: Path, row: dict) -> None:
    """Append a row; new columns are added by rewriting the file if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], list(row)
    if path.exists():
        with path.open() as f:
            r = csv.DictReader(f)
            rows = list(r)
            fields = list(r.fieldnames or []) + [k for k in row if k not in (r.fieldnames or [])]
    rows.append(row)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def system_info() -> dict:
    info = {
        "host": socket.gethostname(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    try:
        import tensorrt

        info["tensorrt"] = tensorrt.__version__
    except ImportError:
        pass
    return info


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")
