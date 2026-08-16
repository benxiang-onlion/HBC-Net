#!/usr/bin/env python3
from __future__ import annotations

"""Convert the CT-only AMOS22 Hugging Face mirror to nnU-Net Dataset218.

Expected source layout::

    <input_root>/
    ├── train/
    │   ├── imagesTr/*.nii.gz   (200 CT images)
    │   └── labelsTr/*.nii.gz   (200 labels)
    └── valid/
        ├── imagesVa/*.nii.gz   (100 CT images)
        └── labelsVa/*.nii.gz   (100 labels)

Output layout::

    $nnUNet_raw/Dataset218_AMOS2022_postChallenge_task1/
    ├── imagesTr/*_0000.nii.gz  (200)
    ├── labelsTr/*.nii.gz       (200)
    ├── imagesTs/*_0000.nii.gz  (100 held-out validation images)
    ├── labelsTs/*.nii.gz       (100 held-out validation labels)
    ├── dataset.json
    └── amos_ct_conversion_manifest.json

The official AMOS validation split is deliberately retained as an external
held-out set. It is NOT merged into nnU-Net training data.

The default transfer mode is ``auto``: hard-link first (no duplicate storage),
then copy if hard-linking is not possible across filesystems.
"""

import argparse
import gc
import json
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np

try:
    import nibabel as nib
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "nibabel is required. Install it in the active environment, for example: "
        "python -m pip install nibabel"
    ) from exc


DATASET_ID = 218
TASK_NAME = "AMOS2022_postChallenge_task1"
EXPECTED_TRAIN_CASES = 200
EXPECTED_VALID_CASES = 100
EXPECTED_LABELS = set(range(16))

# Keep names aligned with the AMOS HBC-Sem9 codebook bundled with this project.
LABELS: Dict[str, int] = {
    "background": 0,
    "spleen": 1,
    "kidney_right": 2,
    "kidney_left": 3,
    "gallbladder": 4,
    "esophagus": 5,
    "liver": 6,
    "stomach": 7,
    "aorta": 8,
    "inferior_vena_cava": 9,
    "pancreas": 10,
    "adrenal_gland_right": 11,
    "adrenal_gland_left": 12,
    "duodenum": 13,
    "urinary_bladder": 14,
    "prostate_or_uterus": 15,
}


def _strip_nii_suffix(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    raise ValueError(f"Expected a NIfTI filename, got: {name}")


def _image_case_id(path: Path) -> str:
    """Normalize a source image name without destroying AMOS case numbers.

    Examples:
        amos_0001.nii.gz       -> amos_0001
        amos_0001_0000.nii.gz  -> amos_0001

    We only remove a modality suffix when two four-digit numeric suffixes are
    present. Therefore the legitimate case id ``amos_0001`` never becomes
    ``amos``.
    """
    stem = _strip_nii_suffix(path.name)
    match = re.fullmatch(r"(.+_\d{4})_\d{4}", stem)
    return match.group(1) if match else stem


def _label_case_id(path: Path) -> str:
    return _strip_nii_suffix(path.name)


def _collect_cases(folder: Path, *, images: bool) -> Dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Required directory not found: {folder}")

    files = sorted(folder.glob("*.nii.gz"))
    if not files:
        raise RuntimeError(f"No NIfTI files found in: {folder}")

    result: Dict[str, Path] = {}
    for path in files:
        case_id = _image_case_id(path) if images else _label_case_id(path)
        if case_id in result:
            raise RuntimeError(
                f"Duplicate normalized case id {case_id!r}: "
                f"{result[case_id]} and {path}"
            )
        result[case_id] = path
    return result


def _check_pairs(
    split_name: str,
    image_dir: Path,
    label_dir: Path,
) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    images = _collect_cases(image_dir, images=True)
    labels = _collect_cases(label_dir, images=False)

    missing_labels = sorted(set(images) - set(labels))
    missing_images = sorted(set(labels) - set(images))

    if missing_labels or missing_images:
        lines = [f"{split_name}: image/label pairing failed."]
        if missing_labels:
            lines.append(
                f"  images without labels ({len(missing_labels)}): "
                + ", ".join(missing_labels[:20])
            )
        if missing_images:
            lines.append(
                f"  labels without images ({len(missing_images)}): "
                + ", ".join(missing_images[:20])
            )
        raise RuntimeError("\n".join(lines))

    return images, labels


def _validate_case_id(case_id: str) -> None:
    if not re.fullmatch(r"amos_\d{4}", case_id):
        raise RuntimeError(
            f"Unexpected AMOS case id {case_id!r}. Expected names such as amos_0001.nii.gz."
        )


def _validate_nifti_pair(
    case_id: str,
    image_path: Path,
    label_path: Path,
    *,
    full_label_check: bool,
) -> Counter:
    image = nib.load(str(image_path))
    label = nib.load(str(label_path))

    image_shape = tuple(int(x) for x in image.shape)
    label_shape = tuple(int(x) for x in label.shape)

    if len(image_shape) != 3:
        raise RuntimeError(f"{case_id}: image must be 3D, got {image_shape}: {image_path}")
    if len(label_shape) != 3:
        raise RuntimeError(f"{case_id}: label must be 3D, got {label_shape}: {label_path}")
    if image_shape != label_shape:
        raise RuntimeError(
            f"{case_id}: image/label shape mismatch: image={image_shape}, label={label_shape}"
        )

    if not np.allclose(image.affine, label.affine, rtol=0.0, atol=1e-4):
        raise RuntimeError(
            f"{case_id}: image/label affine mismatch. Refusing to resample or guess orientation.\n"
            f"image={image_path}\nlabel={label_path}"
        )

    image_zooms = np.asarray(image.header.get_zooms()[:3], dtype=float)
    label_zooms = np.asarray(label.header.get_zooms()[:3], dtype=float)
    if not np.allclose(image_zooms, label_zooms, rtol=0.0, atol=1e-5):
        raise RuntimeError(
            f"{case_id}: image/label spacing mismatch: "
            f"image={image_zooms.tolist()}, label={label_zooms.tolist()}"
        )

    counts: Counter = Counter()
    if full_label_check:
        arr = np.asanyarray(label.dataobj)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"{case_id}: label contains NaN or infinity: {label_path}")

        if not np.issubdtype(arr.dtype, np.integer):
            rounded = np.rint(arr)
            if not np.allclose(arr, rounded, rtol=0.0, atol=1e-6):
                raise RuntimeError(
                    f"{case_id}: label contains non-integer values, dtype={arr.dtype}: {label_path}"
                )
            arr = rounded.astype(np.int16, copy=False)

        unique, voxel_counts = np.unique(arr, return_counts=True)
        values = {int(x) for x in unique.tolist()}
        unexpected = sorted(values - EXPECTED_LABELS)
        if unexpected:
            raise RuntimeError(
                f"{case_id}: unexpected labels {unexpected}; AMOS-CT expects only 0..15: {label_path}"
            )
        counts.update({int(v): int(n) for v, n in zip(unique, voxel_counts)})
        del arr, unique, voxel_counts
        gc.collect()

    return counts


def _validate_split_geometry(
    split_name: str,
    images: Mapping[str, Path],
    labels: Mapping[str, Path],
    *,
    full_label_check: bool,
) -> Counter:
    aggregate: Counter = Counter()
    total = len(images)
    print(
        f"\nValidating {split_name}: {total} paired cases "
        f"(full_label_check={full_label_check})"
    )

    for index, case_id in enumerate(sorted(images), start=1):
        _validate_case_id(case_id)
        aggregate.update(
            _validate_nifti_pair(
                case_id,
                images[case_id],
                labels[case_id],
                full_label_check=full_label_check,
            )
        )
        if index == total or index % 10 == 0:
            print(f"  {split_name}: {index}/{total}", flush=True)

    return aggregate


def _safe_remove_dataset_folder(path: Path) -> None:
    if not path.name.startswith("Dataset"):
        raise RuntimeError(f"Refusing to remove suspicious output path: {path}")
    shutil.rmtree(path)


def _transfer_file(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Destination already exists: {dst}")

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    if mode == "hardlink":
        os.link(src, dst)
        return "hardlink"

    if mode == "symlink":
        dst.symlink_to(src.resolve())
        return "symlink"

    if mode != "auto":
        raise ValueError(f"Unknown transfer mode: {mode}")

    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def _dataset_json(num_training: int) -> dict:
    return {
        "channel_names": {"0": "CT"},
        "labels": LABELS,
        "numTraining": int(num_training),
        "file_ending": ".nii.gz",
        "name": TASK_NAME,
        "reference": "AMOS22",
        "release": "AMOS22 CT-only NIfTI mirror",
        "description": (
            "AMOS22 Task1 CT. The 200 CT training cases are used as nnU-Net "
            "training data. The 100 official CT validation cases are retained "
            "as imagesTs/labelsTs for held-out HBC evaluation and are not "
            "merged into training."
        ),
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
        "source_split_policy": {
            "imagesTr_labelsTr": "AMOS CT train (200 cases)",
            "imagesTs_labelsTs": "AMOS CT official validation held out (100 cases)",
        },
    }


def _count_nii(folder: Path) -> int:
    return len(list(folder.glob("*.nii.gz")))


def convert(args: argparse.Namespace) -> Path:
    input_root = args.input_root.expanduser().resolve()
    output_root_value = args.output_root or os.environ.get("nnUNet_raw")
    if not output_root_value:
        raise RuntimeError(
            "nnUNet_raw is not set. Export it first or pass --output-root explicitly."
        )
    output_root = Path(output_root_value).expanduser().resolve()

    source_dirs = {
        "train_images": input_root / "train" / "imagesTr",
        "train_labels": input_root / "train" / "labelsTr",
        "valid_images": input_root / "valid" / "imagesVa",
        "valid_labels": input_root / "valid" / "labelsVa",
    }

    train_images, train_labels = _check_pairs(
        "train", source_dirs["train_images"], source_dirs["train_labels"]
    )
    valid_images, valid_labels = _check_pairs(
        "valid", source_dirs["valid_images"], source_dirs["valid_labels"]
    )

    overlap = sorted(set(train_images) & set(valid_images))
    if overlap:
        raise RuntimeError(
            f"Train/validation case overlap detected ({len(overlap)}): {overlap[:20]}"
        )

    print("\nAMOS-CT source summary")
    print("  input_root       :", input_root)
    print("  train pairs      :", len(train_images))
    print("  validation pairs :", len(valid_images))

    if not args.allow_count_mismatch:
        if len(train_images) != EXPECTED_TRAIN_CASES:
            raise RuntimeError(
                f"Expected {EXPECTED_TRAIN_CASES} training pairs, found {len(train_images)}. "
                "Use --allow-count-mismatch only for a deliberate subset/debug conversion."
            )
        if len(valid_images) != EXPECTED_VALID_CASES:
            raise RuntimeError(
                f"Expected {EXPECTED_VALID_CASES} validation pairs, found {len(valid_images)}. "
                "Use --allow-count-mismatch only for a deliberate subset/debug conversion."
            )

    train_counts = _validate_split_geometry(
        "train",
        train_images,
        train_labels,
        full_label_check=args.full_label_check,
    )
    valid_counts = _validate_split_geometry(
        "valid",
        valid_images,
        valid_labels,
        full_label_check=args.full_label_check,
    )

    if args.full_label_check:
        train_present = {lab for lab, count in train_counts.items() if count > 0}
        valid_present = {lab for lab, count in valid_counts.items() if count > 0}
        print("\nAggregate label presence")
        print("  train labels present :", sorted(train_present))
        print("  valid labels present :", sorted(valid_present))
        missing_train = sorted(EXPECTED_LABELS - train_present)
        if missing_train:
            raise RuntimeError(
                f"Training set is missing expected aggregate labels: {missing_train}"
            )

    print("\nSource validation: PASS")

    dataset_name = f"Dataset{args.dataset_id:03d}_{TASK_NAME}"
    out_base = output_root / dataset_name

    if args.validate_only:
        print("\nValidation completed successfully; --validate-only means nothing was written.")
        print("Planned output:", out_base)
        return out_base

    if out_base.exists():
        if args.overwrite:
            print(f"\nRemoving existing output because --overwrite was supplied: {out_base}")
            _safe_remove_dataset_folder(out_base)
        elif any(out_base.iterdir()):
            raise FileExistsError(
                f"Output dataset already exists and is not empty: {out_base}\n"
                "Move it aside or rerun with --overwrite after confirming it is safe to replace."
            )

    images_tr = out_base / "imagesTr"
    labels_tr = out_base / "labelsTr"
    images_ts = out_base / "imagesTs"
    labels_ts = out_base / "labelsTs"
    for folder in (images_tr, labels_tr, images_ts, labels_ts):
        folder.mkdir(parents=True, exist_ok=True)

    transfer_counts: Counter = Counter()

    print("\nCreating nnU-Net training split...")
    for index, case_id in enumerate(sorted(train_images), start=1):
        transfer_counts[
            _transfer_file(
                train_images[case_id],
                images_tr / f"{case_id}_0000.nii.gz",
                args.transfer_mode,
            )
        ] += 1
        transfer_counts[
            _transfer_file(
                train_labels[case_id],
                labels_tr / f"{case_id}.nii.gz",
                args.transfer_mode,
            )
        ] += 1
        if index == len(train_images) or index % 20 == 0:
            print(f"  train: {index}/{len(train_images)}", flush=True)

    print("\nCreating held-out validation/test split...")
    for index, case_id in enumerate(sorted(valid_images), start=1):
        transfer_counts[
            _transfer_file(
                valid_images[case_id],
                images_ts / f"{case_id}_0000.nii.gz",
                args.transfer_mode,
            )
        ] += 1
        transfer_counts[
            _transfer_file(
                valid_labels[case_id],
                labels_ts / f"{case_id}.nii.gz",
                args.transfer_mode,
            )
        ] += 1
        if index == len(valid_images) or index % 20 == 0:
            print(f"  valid: {index}/{len(valid_images)}", flush=True)

    _write_json(out_base / "dataset.json", _dataset_json(len(train_images)))

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "input_root": str(input_root),
        "output_dataset": str(out_base),
        "dataset_id": int(args.dataset_id),
        "dataset_name": dataset_name,
        "split_policy": "200 AMOS CT train -> imagesTr/labelsTr; 100 official CT validation -> imagesTs/labelsTs",
        "train_cases": sorted(train_images),
        "heldout_validation_cases": sorted(valid_images),
        "counts": {
            "imagesTr": _count_nii(images_tr),
            "labelsTr": _count_nii(labels_tr),
            "imagesTs": _count_nii(images_ts),
            "labelsTs": _count_nii(labels_ts),
        },
        "transfer_method_counts": dict(sorted(transfer_counts.items())),
        "full_label_check": bool(args.full_label_check),
    }
    _write_json(out_base / "amos_ct_conversion_manifest.json", manifest)

    expected_counts = {
        "imagesTr": len(train_images),
        "labelsTr": len(train_labels),
        "imagesTs": len(valid_images),
        "labelsTs": len(valid_labels),
    }
    actual_counts = manifest["counts"]
    if actual_counts != expected_counts:
        raise RuntimeError(
            f"Post-conversion count mismatch: expected={expected_counts}, actual={actual_counts}"
        )

    print("\n========================================")
    print("AMOS22-CT -> nnU-Net conversion complete")
    print("========================================")
    print("Output dataset:", out_base)
    for key in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        print(f"  {key}: {actual_counts[key]}")
    print("Transfer methods:", dict(sorted(transfer_counts.items())))
    print("dataset.json:", out_base / "dataset.json")
    print("manifest    :", out_base / "amos_ct_conversion_manifest.json")

    return out_base


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the CT-only AMOS22 Hugging Face mirror into nnU-Net "
            "Dataset218 while keeping the 100-case validation set held out."
        )
    )
    parser.add_argument(
        "input_root",
        type=Path,
        help=(
            "Source root containing train/imagesTr, train/labelsTr, "
            "valid/imagesVa, and valid/labelsVa."
        ),
    )
    parser.add_argument(
        "-d",
        "--dataset-id",
        type=int,
        default=DATASET_ID,
        help="nnU-Net dataset ID (default: 218).",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="nnUNet_raw root. Defaults to the nnUNet_raw environment variable.",
    )
    parser.add_argument(
        "--transfer-mode",
        choices=("auto", "hardlink", "copy", "symlink"),
        default="auto",
        help=(
            "How to populate Dataset218. auto tries hard links first and falls "
            "back to copying (default)."
        ),
    )
    parser.add_argument(
        "--full-label-check",
        action="store_true",
        help=(
            "Load every segmentation and verify integer labels are restricted "
            "to 0..15. Recommended for the first conversion."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate source pairs/geometry/labels without creating Dataset218.",
    )
    parser.add_argument(
        "--allow-count-mismatch",
        action="store_true",
        help=(
            "Allow counts other than 200 training and 100 validation cases. "
            "Only use for deliberate debugging subsets."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and recreate an existing Dataset218 output folder.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.dataset_id < 1 or args.dataset_id > 999:
        parser.error("--dataset-id must be between 1 and 999")

    convert(args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
