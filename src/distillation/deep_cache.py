"""Content and configuration identity for sequential video analysis."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def analysis_key(**inputs: Any) -> str:
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_checkpoint(path: Path, key: str) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("analysis_key") == key and data.get("completed") is True:
        return data
    return None


def publish_checkpoint(path: Path, data: dict[str, Any] | list[dict[str, Any]]) -> None:
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
