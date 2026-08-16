#!/usr/bin/env python3
"""Decode nine HBC probability/logit maps into a semantic 0..117 volume."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256  # noqa: E402
from hbcnet.decoding import DecodeConfig, decode_logits, decode_probabilities  # noqa: E402
from hbcnet.io import Volume, load_volume, save_volume  # noqa: E402
from hbcnet.postprocessing import filter_semantic_components, load_label_categories  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="9-channel .npy/.npz/.nii[.gz]")
    parser.add_argument("output", type=Path, help="semantic output volume")
    parser.add_argument(
        "--input-kind",
        choices=("probabilities", "logits"),
        default="probabilities",
    )
    parser.add_argument("--channel-axis", type=int, default=0)
    parser.add_argument(
        "--decode-config",
        type=Path,
        default=ROOT / "configs/totalseg117/decode.yaml",
    )
    parser.add_argument(
        "--codebook-csv",
        type=Path,
        default=ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
    )
    parser.add_argument(
        "--codebook-json",
        type=Path,
        default=ROOT
        / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
    )
    parser.add_argument(
        "--component-categories",
        type=Path,
        default=ROOT
        / "artifacts/postprocessing/totalseg117_component_categories.csv",
    )
    parser.add_argument(
        "--skip-component-filter",
        action="store_true",
        help="diagnostic only; the declared paper pipeline enables the filter",
    )
    args = parser.parse_args()

    input_volume = load_volume(args.input)
    codebook = HBCCodebook.from_json_and_csv(
        args.codebook_json,
        args.codebook_csv,
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    config = DecodeConfig.load(args.decode_config)
    if args.input_kind == "logits":
        semantic = decode_logits(
            input_volume.data,
            codebook,
            config,
            channel_axis=args.channel_axis,
        )
    else:
        semantic = decode_probabilities(
            input_volume.data,
            codebook,
            config,
            channel_axis=args.channel_axis,
        )

    if config.decoded_cc and not args.skip_component_filter:
        categories, statuses = load_label_categories(args.component_categories)
        unresolved = [label for label, status in statuses.items() if status != "VERIFIED"]
        if unresolved:
            print(
                "WARNING: component-category mapping is not author-verified; "
                "see artifacts/postprocessing/totalseg117_component_categories.csv",
                file=sys.stderr,
            )
        semantic = filter_semantic_components(
            semantic,
            categories,
            connectivity=config.connectivity,
        )

    save_volume(
        args.output,
        Volume(
            semantic.astype(np.uint16, copy=False),
            affine=input_volume.affine,
            header=input_volume.header,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
