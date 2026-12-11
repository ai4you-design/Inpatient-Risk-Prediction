from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

DEFAULT_LOG_DIR = Path("logs")


def log_dir() -> Path:
    return Path(os.environ.get("IRP_LOG_DIR", DEFAULT_LOG_DIR))


def log_prediction(record: Mapping[str, Any]) -> None:
    try:
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).astimezone()
        payload = {
            "ts": stamp.isoformat(timespec="seconds"),
            "kind": "prediction",
            **{k: v for k, v in record.items()},
        }
        path = directory / f"predictions-{stamp:%Y%m}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[irp] 日志写入失败: {type(exc).__name__}: {exc}", file=sys.stderr)
