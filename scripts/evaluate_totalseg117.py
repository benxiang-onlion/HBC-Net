#!/usr/bin/env python3
"""Evaluate semantic predictions with the paper's present-class Dice rule."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.io import load_volume  # noqa: E402
from hbcnet.metrics import aggregate_present_class_dice  # noqa: E402


def load_reporting_categories(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            result[int(row["label_id"])] = row["reporting_category"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_dir", type=Path)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("--pattern", default="*.nii.gz")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--categories",
        type=Path,
        default=ROOT
        / "artifacts/postprocessing/totalseg117_component_categories.csv",
    )
    args = parser.parse_args()

    prediction_paths = sorted(args.prediction_dir.glob(args.pattern))
    if not prediction_paths:
        raise SystemExit("No prediction files found")
    reference_by_name = {path.name: path for path in args.reference_dir.glob(args.pattern)}
    missing = [path.name for path in prediction_paths if path.name not in reference_by_name]
    if missing:
        raise SystemExit(f"Missing references for: {missing[:5]}")

    predictions = [load_volume(path).data for path in prediction_paths]
    references = [load_volume(reference_by_name[path.name]).data for path in prediction_paths]
    summary = aggregate_present_class_dice(
        predictions,
        references,
        class_ids=range(1, 118),
        reporting_categories=load_reporting_categories(args.categories),
    )
    payload = summary.to_dict()
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
