#!/usr/bin/env python3
"""Create a read-only inventory of existing corpus files.

The script never changes source files. It streams each file once to compute
SHA-256, byte size, line count for text-like files, and UTF-8 validity.
The JSONL report is written separately and excluded from its own scan.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {
    ".txt", ".text", ".jsonl", ".json", ".csv", ".tsv", ".md",
    ".html", ".htm", ".xml", ".yaml", ".yml", ".py", ".rst",
}
CHUNK_SIZE = 8 * 1024 * 1024


def inspect_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    newline_count = 0
    utf8_valid = True
    is_text = path.suffix.lower() in TEXT_SUFFIXES
    decoder = codecs.getincrementaldecoder("utf-8")("strict") if is_text else None
    last_byte = b""

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            if is_text:
                newline_count += chunk.count(b"\\n")
                last_byte = chunk[-1:]
                if decoder is not None:
                    try:
                        decoder.decode(chunk, final=False)
                    except UnicodeDecodeError:
                        utf8_valid = False
                        decoder = None

    if decoder is not None:
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            utf8_valid = False

    line_count = None
    if is_text and utf8_valid:
        line_count = newline_count + (1 if size and last_byte != b"\\n" else 0)

    return {
        "path": path.as_posix(),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "line_count": line_count,
        "utf8_valid": utf8_valid if is_text else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/existing_inventory.jsonl"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    if not root.exists() or not root.is_dir():
        parser.error(f"root directory does not exist: {root}")

    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.resolve() != output
    )

    records = []
    for file_path in files:
        try:
            record = inspect_file(file_path)
            record["path"] = file_path.resolve().relative_to(root).as_posix()
            records.append(record)
            print(f"Inventoried {record['path']} ({record['bytes']} bytes)")
        except OSError as exc:
            records.append({
                "path": file_path.resolve().as_posix(),
                "error": str(exc),
            })
            print(f"WARNING: could not read {file_path}: {exc}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\\n")

    total_bytes = sum(record.get("bytes", 0) for record in records)
    errors = sum("error" in record for record in records)
    print(f"\\nFiles inventoried: {len(records)}")
    print(f"Total bytes: {total_bytes}")
    print(f"Report: {output}")
    print(f"Read errors: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
