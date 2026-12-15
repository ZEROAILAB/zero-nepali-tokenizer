#!/usr/bin/env python3
"""Export a tokenizer vocabulary as stable token-ID rows for one artifact."""

import argparse
import csv
import hashlib
from pathlib import Path

from tokenizers import Tokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/zero_ne_tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("tokenizer/releases/zero_ne_vocab.csv"))
    parser.add_argument("--version", required=True, help="Immutable tokenizer release/version label")
    args = parser.parse_args()

    if not args.tokenizer.is_file():
        raise SystemExit(f"Tokenizer file not found: {args.tokenizer}")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab = tokenizer.get_vocab()
    rows = sorted(vocab.items(), key=lambda item: item[1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tokenizer_version", "tokenizer_sha256", "token_id", "token"])
        digest = sha256_file(args.tokenizer)
        for token, token_id in rows:
            writer.writerow([args.version, digest, token_id, token])

    print(f"Exported {len(rows):,} tokens to {args.output}")
    print(f"Tokenizer SHA-256: {digest}")
    print("Token IDs are valid only for this exact tokenizer artifact/version.")


if __name__ == "__main__":
    main()
