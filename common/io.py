"""JSONL helpers. Every pipeline script appends to its output and skips IDs already written."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_models(path: str | Path, model: type[M]) -> list[M]:
    return [model.model_validate(row) for row in read_jsonl(path)]


def append_jsonl(path: str | Path, rows: Iterable[BaseModel | dict]) -> int:
    """Append rows and flush each one, so a crash mid-run loses at most the current row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a") as f:
        for row in rows:
            if isinstance(row, BaseModel):
                f.write(row.model_dump_json() + "\n")
            else:
                f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            n += 1
    return n


def write_jsonl(path: str | Path, rows: Iterable[BaseModel | dict]) -> int:
    Path(path).unlink(missing_ok=True)
    return append_jsonl(path, rows)


def existing_ids(path: str | Path, key: str) -> set[str]:
    return {str(row[key]) for row in read_jsonl(path) if key in row}


def skip_existing(items: Iterable[M], path: str | Path, key: str) -> list[M]:
    """Drop items whose `key` already appears in the output file (resumability)."""
    done = existing_ids(path, key)
    return [it for it in items if str(getattr(it, key)) not in done]
