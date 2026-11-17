from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f"{body}\n" if rows else "", encoding="utf-8")
    return path


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".jsonl.tmp")
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    temp_path.write_text(f"{body}\n" if rows else "", encoding="utf-8")
    os.replace(temp_path, path)
    return path
