#!/usr/bin/env python3
"""Build an immutable execution manifest from actual local artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.decoding import DecodeConfig  # noqa: E402
from hbcnet.manifests import ExecutionManifest, capture_environment  # noqa: E402


def load_yaml(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=ROOT)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-epoch", type=int, required=True)
    parser.add_argument(
        "--train-config", type=Path, default=ROOT / "configs/totalseg117/train.yaml"
    )
    parser.add_argument(
        "--decode-config", type=Path, default=ROOT / "configs/totalseg117/decode.yaml"
    )
    parser.add_argument("--prediction", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    training = load_yaml(args.train_config)
    decoding = DecodeConfig.load(args.decode_config).to_dict()
    training["captured_environment"] = capture_environment()
    manifest = ExecutionManifest.create(
        experiment_id=args.experiment_id,
        repository=args.repository,
        artifact_paths={
            "split": args.split,
            "plan": args.plan,
            "ordinary_binary_codebook_csv": ROOT
            / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
            "ordinary_binary_codebook_json": ROOT
            / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
            "training_config": args.train_config,
            "decode_config": args.decode_config,
        },
        training_configuration=training,
        decoding_configuration=decoding,
        checkpoint_path=args.checkpoint,
        checkpoint_epoch=args.checkpoint_epoch,
        prediction_paths=args.prediction,
        evaluator={"config": "configs/totalseg117/evaluator.yaml"},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.write(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
