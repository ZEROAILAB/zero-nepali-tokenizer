#!/usr/bin/env python3
"""Download the pinned Nepali IndicCorp v2 source into quarantine and verify it."""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

DATASET_ID = "ZERO-DATA-NE-TEXT-SOURCE-0002"
REVISION = "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f"
URL = (
    "https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/"
    + REVISION
    + "/data/ne.txt"
)
EXPECTED_BYTES = 14_773_136_386
EXPECTED_SHA256 = "620c57b23214ab72a8c659579f6d78dde1fbd24ffef78bf98aa833e85b354452"
OUTPUT = Path("data/raw/quarantine/indiccorp_v2/ne.txt")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args()

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {output}")
        print("Use --force only if you intentionally want to replace it.")
        return 2

    free = shutil.disk_usage(output.parent).free
    required = EXPECTED_BYTES + (2 * 1024 * 1024 * 1024)
    if free < required:
        print(
            f"Insufficient free disk space: {free / 1e9:.2f} GB available; "
            f"at least {required / 1e9:.2f} GB recommended."
        )
        return 2

    partial = output.with_suffix(output.suffix + ".part")
    request = urllib.request.Request(
        URL,
        headers={"User-Agent": "ZERO-Nepali-Data-Engine/0.1 (research dataset downloader)"},
    )

    print(f"Dataset: {DATASET_ID}")
    print(f"Pinned source revision: {REVISION}")
    print(f"Expected size: {EXPECTED_BYTES / 1e9:.2f} GB")
    print(f"Destination: {output}")
    print("Downloading to a quarantine directory; this does not approve model-training use.")

    try:
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as target:
            total = 0
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                total += len(chunk)
                print(f"Downloaded {total / 1e9:.2f} GB", end="\r", flush=True)
        print()
        if total != EXPECTED_BYTES:
            raise ValueError(f"Size mismatch: expected {EXPECTED_BYTES}, received {total}")
        actual_hash = sha256_file(partial)
        if actual_hash != EXPECTED_SHA256:
            raise ValueError(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, received {actual_hash}")
        partial.replace(output)
    except Exception as exc:
        print(f"Download/verification failed: {exc}", file=sys.stderr)
        print(f"Partial data, if any, remains at: {partial}", file=sys.stderr)
        return 1

    print("DOWNLOAD VERIFIED")
    print(f"Bytes: {EXPECTED_BYTES}")
    print(f"SHA-256: {EXPECTED_SHA256}")
    print(f"Saved: {output}")
    print("Rights status remains REVIEW_REQUIRED pending source-level and intended-use review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
