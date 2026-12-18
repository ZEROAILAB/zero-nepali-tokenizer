#!/usr/bin/env python3
"""Download ZERO corpus expansion batch 01 into an isolated staging directory.

Nothing in the existing corpus is modified, renamed, moved, or deleted.
Downloads are opt-in: run with --download after reviewing the batch guide.
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data" / "raw" / "expansion_2026_12" / "batch01"
MANIFEST = ROOT / "data" / "manifests" / "expansion_batch01_downloads.jsonl"

SOURCES = [
    {
        "id": "FINEWEB2-NEPALI-NPI-DEVA",
        "repo_id": "HuggingFaceFW/fineweb-2",
        "revision": "v2.1.1",
        "destination": "fineweb2_nepali",
        "allow_patterns": ["data/npi_Deva/train/*"],
        "reported_disk_size": "6.22 GB",
        "role": "Nepali base-model pretraining candidate",
    },
    {
        "id": "FINEWEB-EDU-10BT",
        "repo_id": "HuggingFaceFW/fineweb-edu",
        "revision": "v1.0.0",
        "destination": "fineweb_edu_10bt",
        "allow_patterns": ["sample/10BT/*.parquet"],
        "reported_disk_size": "28.5 GB",
        "role": "English educational/base-model pretraining candidate",
    },
    {
        "id": "AYA-COLLECTION-NEPALI",
        "repo_id": "CohereLabs/aya_collection_language_split",
        "revision": "e87b2ce6fc2f371741583b871a7517940ade7983",
        "destination": "aya_nepali",
        "allow_patterns": [
            "nepali/train-*.parquet",
            "nepali/validation-*.parquet",
            "nepali/test-*.parquet",
        ],
        "reported_disk_size": "1.49 GB",
        "role": "Nepali assistant instruction/SFT candidate; validation/test held out",
    },
]

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_existing_hashes(path: Path | None) -> set[str]:
    hashes: set[str] = set()
    if path is None:
        return hashes
    if not path.exists():
        raise FileNotFoundError(f"Existing inventory not found: {path}")
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            value = item.get("sha256")
            if isinstance(value, str) and len(value) == 64:
                hashes.add(value.lower())
    return hashes

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Actually download; without this flag only preview.")
    parser.add_argument("--existing-inventory", type=Path, default=None,
                        help="Optional JSONL from inventory_existing.py for exact file-hash comparison.")
    parser.add_argument("--minimum-free-gib", type=float, default=45.0)
    args = parser.parse_args()

    print("ZERO corpus expansion batch 01")
    print("Isolated destination:", STAGING)
    print("Existing corpus will not be modified.")
    for source in SOURCES:
        print(f"- {source['id']}: {source['reported_disk_size']} | {source['role']} | {source['revision']}")
    print("Estimated dataset artifact total: about 36.21 GB.")
    print("This is Parquet/download size, not extracted plain-text volume.")
    print("All files remain quarantined until rights, quality and document-level deduplication pass.")

    if not args.download:
        print("Preview only. Add --download to start transfer.")
        return 0
    if snapshot_download is None:
        print("Install dependency: python3 -m pip install -U 'huggingface_hub[hf_transfer]'", file=sys.stderr)
        return 2

    free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gib < args.minimum_free_gib:
        print(f"Insufficient free space: {free_gib:.1f} GiB available; {args.minimum_free_gib:.1f} GiB required.", file=sys.stderr)
        return 3

    existing_hashes = load_existing_hashes(args.existing_inventory)
    STAGING.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    records: list[dict[str, Any]] = []

    for source in SOURCES:
        local_dir = STAGING / source["destination"]
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {source['id']} into {local_dir}")
        snapshot_download(
            repo_id=source["repo_id"],
            repo_type="dataset",
            revision=source["revision"],
            local_dir=str(local_dir),
            allow_patterns=source["allow_patterns"],
        )
        for file_path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            if ".cache" in file_path.parts:
                continue
            digest = sha256_file(file_path)
            exact_duplicate = digest in existing_hashes
            records.append({
                "dataset_id": source["id"],
                "repo_id": source["repo_id"],
                "revision": source["revision"],
                "path": file_path.relative_to(ROOT).as_posix(),
                "bytes": file_path.stat().st_size,
                "sha256": digest,
                "exact_file_duplicate_in_existing_inventory": exact_duplicate,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "EXACT_FILE_DUPLICATE_REVIEW_REQUIRED" if exact_duplicate else "QUARANTINED_REVIEW_REQUIRED",
            })

    with MANIFEST.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_bytes = sum(record["bytes"] for record in records)
    exact_duplicates = sum(record["exact_file_duplicate_in_existing_inventory"] for record in records)
    print(f"Transfer complete. Files: {len(records)}; bytes: {total_bytes}; exact whole-file matches: {exact_duplicates}")
    print("Manifest:", MANIFEST)
    print("No files were merged into a training corpus.")
    print("Document-level exact and near-duplicate checks are still required.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
