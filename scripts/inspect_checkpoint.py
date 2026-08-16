#!/usr/bin/env python3
"""Hash a PyTorch checkpoint and inspect non-tensor metadata safely when possible."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.manifests import sha256_file  # noqa: E402


def summarize(value):
    if isinstance(value, torch.Tensor):
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, dict):
        return {str(key): summarize(item) for key, item in value.items() if key != "state_dict"}
    if isinstance(value, (list, tuple)):
        return [summarize(item) for item in value[:20]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"type": type(value).__name__}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--unsafe-legacy-load",
        action="store_true",
        help="allow legacy pickle loading when weights_only=True is unsupported",
    )
    args = parser.parse_args()
    payload = {
        "path": args.checkpoint.as_posix(),
        "bytes": args.checkpoint.stat().st_size,
        "sha256": sha256_file(args.checkpoint),
    }
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        payload["metadata"] = summarize(checkpoint)
        payload["load_mode"] = "weights_only"
    except Exception as error:
        payload["weights_only_error"] = f"{type(error).__name__}: {error}"
        if args.unsafe_legacy_load:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            payload["metadata"] = summarize(checkpoint)
            payload["load_mode"] = "unsafe_legacy_pickle"
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
