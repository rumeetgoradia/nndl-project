"""Shared CSV input validation; independent of image and model libraries."""

import csv
from pathlib import Path


def read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path} requires CSV columns {sorted(required)}")
        rows = list(reader)
        if any(any(row[key] is None or not row[key].strip() for key in required) for row in rows):
            raise ValueError(f"{path} contains missing required values")
        return rows


def read_mapping(path: Path) -> dict:
    rows = read_csv(path, {"index", "class"})
    result = {row["index"]: row["class"] for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate label indices in {path}")
    if not result or len(set(result.values())) != len(result):
        raise ValueError(f"Empty or duplicate class labels in {path}")
    return result
