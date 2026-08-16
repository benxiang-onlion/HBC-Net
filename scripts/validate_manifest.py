#!/usr/bin/env python3
"""Validate a completed HBC-Net execution manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.manifests import load_manifest, validate_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help="re-hash paths relative to this directory",
    )
    parser.add_argument(
        "--allow-dirty-source",
        action="store_true",
        help="do not require clean_worktree=true",
    )
    args = parser.parse_args()
    errors = validate_manifest(
        load_manifest(args.manifest),
        require_clean_source=not args.allow_dirty_source,
        verify_existing_paths_under=args.artifact_root,
    )
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 1
    print("[PASS] execution manifest is complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
