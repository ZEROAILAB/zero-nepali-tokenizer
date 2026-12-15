#!/usr/bin/env python3
"""Validate ZERO dataset registry metadata; does not grant legal approval."""

import csv
import sys
from pathlib import Path

REGISTRY = Path(__file__).with_name("datasets.csv")
REQUIRED = [
    "dataset_id", "version", "name", "language", "modality", "source_url",
    "source_owner", "license_name", "license_version", "license_url",
    "training_use", "commercial_use", "redistribution", "privacy_review",
    "provenance_evidence", "checksum_sha256", "processing_version",
    "rights_status", "quality_status",
]
ALLOWED_RIGHTS = {"REVIEW_REQUIRED", "APPROVED", "BLOCKED"}


def main() -> int:
    with REGISTRY.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    errors = []
    seen = set()
    for line, row in enumerate(rows, start=2):
        for field in REQUIRED:
            if not row.get(field, "").strip():
                errors.append(f"line {line}: missing {field}")
        dataset_id = row.get("dataset_id", "").strip()
        if dataset_id in seen:
            errors.append(f"line {line}: duplicate dataset_id {dataset_id}")
        seen.add(dataset_id)
        status = row.get("rights_status", "").strip()
        if status not in ALLOWED_RIGHTS:
            errors.append(f"line {line}: invalid rights_status {status!r}")
        if status == "APPROVED":
            if row.get("training_use", "").strip().upper() != "YES":
                errors.append(f"line {line}: APPROVED requires training_use=YES")
            if row.get("provenance_evidence", "").strip() in {"", "NOT_REVIEWED", "UNKNOWN"}:
                errors.append(f"line {line}: APPROVED requires recorded provenance evidence")
            if row.get("checksum_sha256", "").strip() in {"", "UNKNOWN"}:
                errors.append(f"line {line}: APPROVED requires a source checksum")

    if errors:
        print("Registry validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Registry metadata valid: {len(rows)} dataset record(s).")
    print("Reminder: passing validation is not legal approval.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
