#!/usr/bin/env python3
"""Decode a tiny in-memory probability volume with the normative codebook."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256  # noqa: E402
from hbcnet.decoding import DecodeConfig, decode_probabilities  # noqa: E402


def main() -> None:
    codebook = HBCCodebook.from_json_and_csv(
        ROOT / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
        ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    labels = [0, 5, 115]
    patterns = [codebook.label_to_codeword[label].bits for label in labels]
    probabilities = np.asarray(patterns, dtype=np.float32).T.reshape(9, 1, 1, 3)
    semantic = decode_probabilities(
        probabilities,
        codebook,
        DecodeConfig.manuscript_totalseg117(
            codebook_sha256=codebook.canonical_digest
        ),
    )
    print("decoded:", semantic.ravel().tolist())


if __name__ == "__main__":
    main()
