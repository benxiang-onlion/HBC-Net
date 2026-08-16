#!/usr/bin/env python3
"""Validate and summarize the normative TotalSegmentator-v2 codebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
    )
    parser.add_argument(
        "--json-codebook",
        type=Path,
        default=ROOT
        / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
    )
    args = parser.parse_args()
    codebook = HBCCodebook.from_json_and_csv(
        args.json_codebook,
        args.csv,
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    print(json.dumps(codebook.to_summary(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
