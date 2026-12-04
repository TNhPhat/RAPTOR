"""Atomic UTF-8 artifacts and stable content hashes."""

import hashlib
import json
import os
from pathlib import Path


def digest(value: object) -> str:
    """Hash canonical JSON; never pass secrets into this function for artifacts."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_json(path: Path):
    """Read UTF-8 JSON; parsing failures propagate to the caller."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Atomically replace a JSON artifact; preserve prior output on serialization failure."""
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(data + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, value: object) -> None:
    """Append one complete JSON record; callers run sequentially, not concurrently."""
    line = json.dumps(value, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read all nonblank JSONL records, reporting a safe line number on malformed input."""
    return parse_jsonl(path.read_text(encoding="utf-8-sig"))


def parse_jsonl(text: str) -> list[dict]:
    """Decode JSONL text that a caller has already loaded or verified."""
    records = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {number}") from error
    return records
