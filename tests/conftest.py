from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256


@pytest.fixture(scope="session")
def repository_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def codebook(repository_root: Path) -> HBCCodebook:
    return HBCCodebook.from_json_and_csv(
        repository_root
        / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
        repository_root / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
