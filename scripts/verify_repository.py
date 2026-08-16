#!/usr/bin/env python3
"""Verify paper--code alignment and optionally enforce release completeness."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbcnet.codebook import (  # noqa: E402
    HBCCodebook,
    TOTALSEG117_CANONICAL_SHA256,
)
from hbcnet.decoding import DecodeConfig  # noqa: E402
from hbcnet.manifests import load_manifest, validate_manifest  # noqa: E402
from hbcnet.postprocessing import (  # noqa: E402
    MANUSCRIPT_COMPONENT_RULES,
    load_label_categories,
)
from hbcnet.progressive import DEFAULT_PROGRESSIVE_ENV, manuscript_schedule  # noqa: E402


class CheckReport:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if condition:
            self.passed.append(message)
        else:
            self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def emit(self, *, as_json: bool = False) -> None:
        payload = {
            "passed": self.passed,
            "warnings": self.warnings,
            "errors": self.errors,
        }
        if as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        for message in self.passed:
            print(f"[PASS] {message}")
        for message in self.warnings:
            print(f"[WARN] {message}")
        for message in self.errors:
            print(f"[FAIL] {message}")
        print(
            f"\nSummary: {len(self.passed)} passed, "
            f"{len(self.warnings)} warnings, {len(self.errors)} failures"
        )


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def check_codebook(report: CheckReport) -> HBCCodebook:
    csv_path = ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv"
    json_path = ROOT / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json"
    codebook = HBCCodebook.from_json_and_csv(
        json_path,
        csv_path,
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    report.check(
        codebook.canonical_digest == TOTALSEG117_CANONICAL_SHA256,
        "Normative ordinary-binary CSV has the manuscript SHA-256",
    )
    report.check(
        (codebook.num_total_bits, codebook.num_group_bits, codebook.num_leaf_bits)
        == (9, 4, 4),
        "Codebook width is exactly 1+4+4 bits",
    )
    report.check(
        len(codebook.foreground_codewords) == 117,
        "Codebook contains 117 foreground classes",
    )
    audit = codebook.audit()
    expected = json.loads(
        (ROOT / "artifacts/codebooks/codebook_audit_binary.json").read_text(
            encoding="utf-8"
        )
    )["geometry"]
    comparisons = {
        "valid_foreground_codewords": audit.valid_foreground_codewords,
        "unassigned_foreground_patterns": audit.unassigned_foreground_patterns,
        "minimum_pairwise_hamming_distance": audit.minimum_pairwise_hamming_distance,
        "mean_pairwise_hamming_distance": audit.mean_pairwise_hamming_distance,
        "mean_within_group_hamming_distance": audit.mean_within_group_hamming_distance,
        "mean_between_group_hamming_distance": audit.mean_between_group_hamming_distance,
        "single_bit_valid_to_valid_rate_all_9_bits": (
            audit.single_bit_valid_to_valid_rate_all_bits
        ),
        "single_bit_valid_to_valid_rate_group_leaf_bits": (
            audit.single_bit_valid_to_valid_rate_hierarchy_bits
        ),
        "equal_distance_invalid_pattern_ties": (
            audit.equal_distance_invalid_pattern_ties
        ),
    }
    for key, actual in comparisons.items():
        reference = expected[key]
        if isinstance(reference, float):
            condition = math.isclose(float(actual), reference, rel_tol=1e-12, abs_tol=1e-12)
        else:
            condition = actual == reference
        report.check(condition, f"Code-space audit matches for {key}")

    pattern_payload = json.loads(
        (ROOT / "artifacts/codebooks/totalseg117_pattern_to_label.json").read_text(
            encoding="utf-8"
        )
    )
    pattern_rows = pattern_payload.get("table", [])
    report.check(
        len(pattern_rows) == 512
        and all(
            int(row["label_id"]) == int(codebook.pattern_to_label_table[index])
            and row["bits"] == format(index, "09b")
            for index, row in enumerate(pattern_rows)
        ),
        "Exported 512-entry pattern table matches the runtime decoder",
    )
    return codebook


def check_configs(report: CheckReport, codebook: HBCCodebook) -> None:
    train = load_yaml(ROOT / "configs/totalseg117/train.yaml")
    decode_payload = load_yaml(ROOT / "configs/totalseg117/decode.yaml")
    decode = DecodeConfig.from_mapping(decode_payload)
    decode.validate(num_bits=codebook.num_total_bits)

    report.check(
        train["model"]["codebook"]["canonical_csv_sha256"]
        == TOTALSEG117_CANONICAL_SHA256,
        "Training configuration binds the normative codebook digest",
    )
    report.check(
        train["model"]["codebook"]["encoding"] == "ordinary_binary_msb_first",
        "Training configuration uses ordinary binary, MSB first",
    )
    report.check(
        train["model"]["modulation"]["detach_coarse_probabilities"] is False,
        "Coarse probabilities remain in the autograd graph",
    )
    report.check(
        train["loss"]["bce_denominator_floor"] == 1e-8
        and train["loss"]["dice_smooth"] == 1e-5,
        "Loss constants match the manuscript",
    )
    report.check(
        train["optimization"]["required_environment"]["HBC_PROGRESSIVE_SCHEDULE"]
        == DEFAULT_PROGRESSIVE_ENV,
        "Progressive environment override matches the manuscript",
    )
    yaml_stages = train["optimization"]["stages"]
    reference_stages = manuscript_schedule()
    report.check(
        len(yaml_stages) == len(reference_stages)
        and all(
            tuple(item["epochs"]) == (stage.start_epoch, stage.end_epoch)
            and math.isclose(item["learning_rate"], stage.learning_rate)
            for item, stage in zip(yaml_stages, reference_stages, strict=True)
        ),
        "Progressive epoch boundaries and learning rates match",
    )
    report.check(
        train["validation"]["probability_to_bit"]
        == {"comparator": "gt", "threshold": 0.5},
        "Training-time bit validation uses p>0.5",
    )
    report.check(
        decode.comparator == "ge" and decode.thresholds == (0.5,) * 9,
        "Final semantic reconstruction uses p>=0.5 for all nine bits",
    )
    report.check(
        decode.invalid_strategy == "group_prioritized_constrained_hamming"
        and decode.same_group_preference
        and decode.tie_break == "lower_label_id",
        "Invalid-pattern repair and tie break match the manuscript",
    )
    report.check(
        decode.decoded_cc and decode.connectivity == 26,
        "Decoded semantic volume enables 26-connected component filtering",
    )
    report.check(
        decode.codebook_sha256 == TOTALSEG117_CANONICAL_SHA256,
        "Decode configuration binds the same codebook digest",
    )


def check_postprocessing(report: CheckReport) -> None:
    thresholds = load_yaml(
        ROOT / "artifacts/postprocessing/totalseg117_component_thresholds.yaml"
    )
    rules = thresholds["rules"]
    for category, reference in MANUSCRIPT_COMPONENT_RULES.items():
        record = rules[category]
        report.check(
            record["minimum"] == reference.minimum
            and record["maximum"] == reference.maximum
            and math.isclose(
                record["fraction_of_largest"], reference.fraction_of_largest
            ),
            f"Component threshold rule matches for {category}",
        )
    categories, statuses = load_label_categories(
        ROOT / "artifacts/postprocessing/totalseg117_component_categories.csv"
    )
    report.check(len(categories) == 117, "Every foreground class has a component category")
    if any(status != "VERIFIED" for status in statuses.values()):
        report.warn(
            "The label-to-component-category mapping is explicit but still marked "
            "AUTHOR_VERIFY_AGAINST_EXECUTED_DECODER"
        )


def check_paper_snapshot(report: CheckReport) -> None:
    main = (ROOT / "paper/HBCNet_Neurocomputing_editorially_corrected.tex").read_text(
        encoding="utf-8"
    )
    supplement = (ROOT / "paper/HBCNet_Neurocomputing_supplement.tex").read_text(
        encoding="utf-8"
    )
    normalized_main = "".join(main.replace("\\allowbreak", "").split())
    normalized_supplement = "".join(supplement.split())
    report.check(
        TOTALSEG117_CANONICAL_SHA256 in normalized_main
        and TOTALSEG117_CANONICAL_SHA256 in normalized_supplement,
        "Paper and supplement contain the normative codebook SHA-256",
    )
    report.check(
        "root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:1000:5e-5"
        in supplement,
        "Supplement contains the configured progressive override",
    )
    report.check(
        "p\\geq0.5" in main and "p\\geq0.5" in supplement,
        "Paper snapshot specifies the final >=0.5 comparator",
    )
    report.check(
        "decoded\\_cc=true" in supplement,
        "Supplement records decoded connected-component filtering",
    )


def check_results(report: CheckReport) -> None:
    results = json.loads(
        (ROOT / "artifacts/results/reported_aggregate_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    total = results["totalsegmentator_v2"]
    report.check(
        total["hbc_net"]["Overall"] == 87.24
        and total["categorical_u_mamba"]["Overall"] == 84.23
        and total["observed_difference"]["Overall"] == 3.01,
        "Reported TotalSegmentator-v2 aggregates match the manuscript",
    )
    amos = results["amos22_ct"]
    report.check(
        amos["mDice_percent"] == 92.13 and amos["mNSD_percent"] == 83.67,
        "Author-reported AMOS22 aggregates match the manuscript",
    )


def check_strict_release(report: CheckReport) -> None:
    required_files = (
        "artifacts/splits/fold0.json",
        "artifacts/plans/nnUNetPlans.json",
        "artifacts/checkpoints/checkpoint_final.pth",
        "artifacts/results/totalseg117_execution_manifest.json",
        "configs/categorical_umamba/baseline.yaml",
        "configs/amos22_ct/author_record.yaml",
    )
    for relative in required_files:
        report.check((ROOT / relative).is_file(), f"Release artifact exists: {relative}")

    completed_records = [
        ROOT / "configs/totalseg117/train.yaml",
        ROOT / "configs/totalseg117/decode.yaml",
        ROOT / "artifacts/postprocessing/totalseg117_component_categories.csv",
        ROOT / "configs/categorical_umamba/baseline.yaml",
        ROOT / "configs/amos22_ct/author_record.yaml",
        ROOT / "artifacts/results/totalseg117_execution_manifest.json",
    ]
    for path in completed_records:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        report.check(
            "AUTHOR_REQUIRED" not in text
            and "AUTHOR_VERIFY" not in text
            and "INCOMPLETE_AUTHOR_RECORD" not in text,
            f"No unresolved author placeholder remains in {path.relative_to(ROOT)}",
        )

    manifest_path = ROOT / "artifacts/results/totalseg117_execution_manifest.json"
    if manifest_path.is_file():
        errors = validate_manifest(
            load_manifest(manifest_path),
            require_clean_source=True,
            verify_existing_paths_under=ROOT,
        )
        report.check(
            not errors,
            "Execution manifest is complete and all local artifact hashes match"
            + (f" ({'; '.join(errors)})" if errors else ""),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also require all author-run artifacts and metadata",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()

    report = CheckReport()
    try:
        codebook = check_codebook(report)
        check_configs(report, codebook)
        check_postprocessing(report)
        check_paper_snapshot(report)
        check_results(report)
        if args.strict:
            check_strict_release(report)
    except Exception as error:  # provide a concise CI failure instead of a traceback
        report.errors.append(f"Verifier raised {type(error).__name__}: {error}")

    report.emit(as_json=args.json)
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
