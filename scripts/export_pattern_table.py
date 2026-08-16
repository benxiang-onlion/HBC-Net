#!/usr/bin/env python3
"""Export the deterministic 512-pattern TotalSegmentator-v2 decoder table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=ROOT / "artifacts/codebooks/totalseg117_pattern_to_label.csv",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=ROOT / "artifacts/codebooks/totalseg117_pattern_to_label.json",
    )
    args = parser.parse_args()
    codebook = HBCCodebook.from_json_and_csv(
        ROOT / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
        ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    names = codebook.label_names()
    valid_codes = codebook.code_to_label
    records = []
    for pattern_int, label_id in enumerate(codebook.pattern_to_label_table.tolist()):
        bits = format(pattern_int, "09b")
        if bits[0] == "0":
            status = "foreground_zero_background"
        elif bits in valid_codes:
            status = "valid_direct_lookup"
        else:
            status = "invalid_repaired"
        records.append(
            {
                "pattern_int": pattern_int,
                "bits": bits,
                "label_id": int(label_id),
                "label_name": names[int(label_id)],
                "status": status,
            }
        )
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    args.json_output.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "codebook_sha256": TOTALSEG117_CANONICAL_SHA256,
                "comparator": "ge",
                "threshold": 0.5,
                "invalid_strategy": "group_prioritized_constrained_hamming",
                "same_group_preference": True,
                "tie_break": "lower_label_id",
                "table": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(args.csv_output)
    print(args.json_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
