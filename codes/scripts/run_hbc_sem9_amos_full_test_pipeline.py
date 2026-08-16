#!/usr/bin/env python


from __future__ import annotations

"""One-command AMOS-CT HBC-Sem9 serial-case pipeline: predict 9 bits, decode, evaluate.

This v2 runner passes all required runtime overrides to the prediction script:
  - explicit model_folder support
  - external custom trainer path
  - HBC training patch size/batch size override
  - no wrapper state_dict issue
  - 9-bit/16-label-manager channel compatibility
  - single-case serial prediction/export to avoid multi-case queues and reduce peak memory
  - correct skip_decode/skip_eval behavior
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NNUNET_RAW_ROOT = Path(os.environ.get("nnUNet_raw", "/code/hbcnet/data/nnUNet_raw"))
AMOS_DATASET_NAME = "Dataset218_AMOS2022_postChallenge_task1"
AMOS_DATASET_DIR = NNUNET_RAW_ROOT / AMOS_DATASET_NAME
DEFAULT_CODEBOOK = PROJECT_ROOT / "configs" / "amos2022_task1_semantic9_144_gray_codebook.json"
DEFAULT_TRAINER_FILE = PROJECT_ROOT / "U-Mamba" / "umamba" / "nnunetv2" / "training" / "nnUNetTrainer" / "nnUNetTrainerHBCSem9AMOS.py"


def run(cmd: List[str], env: dict | None = None) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _looks_like_nnunet_model_folder(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "dataset.json").is_file():
        return False
    if not (path / "plans.json").is_file():
        return False
    return any(child.is_dir() and child.name.startswith("fold_") for child in path.iterdir())


def infer_model_folder_from_output_root(output_root: Path) -> str | None:
    """Infer <model_folder> from paths such as <model>/fold_0/test_outputs."""
    output_root = output_root.resolve()
    for p in [output_root, *output_root.parents]:
        if _looks_like_nnunet_model_folder(p):
            return str(p)
        if p.name.startswith("fold_") and _looks_like_nnunet_model_folder(p.parent):
            return str(p.parent)
    return None


def normalize_ext_trainer_path(path_str: str | None) -> tuple[str | None, str | None]:
    if not path_str:
        return None, None
    p = Path(path_str).expanduser().resolve()
    trainer_dir = p.parent if p.is_file() else p
    package_root = None
    for q in [trainer_dir, *trainer_dir.parents]:
        if (q / "nnunetv2").is_dir():
            package_root = str(q)
            break
    return str(trainer_dir), package_root


def build_subprocess_env(args) -> dict:
    env = os.environ.copy()
    trainer_dir, package_root = normalize_ext_trainer_path(args.nnunet_ext_trainer)
    if trainer_dir:
        env["nnUNet_extTrainer"] = trainer_dir
        print(f"Using nnUNet_extTrainer: {trainer_dir}", flush=True)
    if package_root:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([package_root] + ([old] if old else []))
        print(f"Prepended PYTHONPATH with nnU-Net package root: {package_root}", flush=True)

    # Keep environment consistent with training. Prediction also receives these
    # as explicit CLI arguments, but exporting them helps custom network code.
    env.setdefault("HBC_PATCH_SIZE", args.hbc_patch_size)
    env.setdefault("HBC_BATCH_SIZE", str(args.hbc_batch_size))
    env["HBC_ENCODING_MODE"] = "semantic_9bit_total_seg"
    env.setdefault("HBC_ENCODER_TYPE", "umamba_enc")
    env.setdefault("HBC_FORCE_6_STAGES", "1")
    env.setdefault("HBC_REQUIRED_ENCODER_STAGES", "6")
    if args.codebook_json:
        env["HBC_SEMANTIC9_CODEBOOK"] = str(Path(args.codebook_json).expanduser().resolve())
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
        print(f"Using CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}", flush=True)
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HBC-Sem9 prediction -> decode -> Excel evaluation.")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--input_dir", default=str(AMOS_DATASET_DIR / "imagesTs"))
    ap.add_argument(
        "--labels_dir",
        default=str(AMOS_DATASET_DIR / "labelsTs"),
        help="Optional held-out AMOS labels. Dataset218 conversion does not create labelsTs; when absent, evaluation is skipped automatically.",
    )
    ap.add_argument("--dataset_json", default=str(AMOS_DATASET_DIR / "dataset.json"))
    ap.add_argument("--codebook_json", default=str(DEFAULT_CODEBOOK))
    ap.add_argument("--category_override_csv", default=None)

    ap.add_argument("--model_folder", default=None)
    ap.add_argument("--nnunet_ext_trainer", default=str(DEFAULT_TRAINER_FILE))
    ap.add_argument("--dataset_id", type=int, default=218)
    ap.add_argument("--trainer", default="nnUNetTrainerHBCSem9AMOS")
    ap.add_argument("--plans_identifier", default="nnUNetPlansHBCSem9AMOS")
    ap.add_argument("--configuration", default="3d_fullres")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--checkpoint_name", default="checkpoint_final.pth")
    ap.add_argument("--hbc_patch_size", default=os.environ.get("HBC_PATCH_SIZE", "128,160,160"))
    ap.add_argument("--hbc_batch_size", default=os.environ.get("HBC_BATCH_SIZE", "2"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    ap.add_argument("--cuda_visible_devices", default=None, help="Optional GPU selection for prediction subprocess, for example 1. Use this to test on a GPU not used by training.")
    ap.add_argument("--tile_step_size", type=float, default=0.5)
    ap.add_argument("--disable_tta", action="store_true")
    ap.add_argument("--perform_everything_on_device", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--force_channel_padding", action="store_true")
    ap.add_argument("--legacy_batch_predict", action="store_true", help="Use old multi-case nnU-Net batch prediction. Default is single-case serial prediction.")
    ap.add_argument("--case_ids", default=None, help="Optional comma-separated case ids to test only selected cases, for example amos_0001,amos_0002.")
    ap.add_argument("--keep_tmp_nnunet", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--invalid_strategy", choices=["nearest", "background"], default="nearest")
    ap.add_argument("--no_prefer_same_group", action="store_true")
    ap.add_argument("--bit_cc_min_size", type=int, default=0)
    ap.add_argument("--decoded_cc", action="store_true")
    ap.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=26)
    ap.add_argument("--save_binary_nii", action="store_true")
    ap.add_argument("--save_decode_npz", action="store_true")
    ap.add_argument("--save_invalid_mask", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_processes_preprocessing", type=int, default=1)
    ap.add_argument("--num_processes_segmentation_export", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip_prediction", action="store_true")
    ap.add_argument("--skip_decode", action="store_true")
    ap.add_argument("--skip_eval", action="store_true", help="Skip Excel evaluation. This is automatically implied when --skip_decode is used unless decoded labels already exist and --force_eval_after_skip_decode is set.")
    ap.add_argument("--force_eval_after_skip_decode", action="store_true", help="Run evaluation even if --skip_decode was set. Use only when decoded labels already exist.")
    args = ap.parse_args()

    codebook_path = Path(args.codebook_json).expanduser()
    dataset_json_path = Path(args.dataset_json).expanduser()
    input_dir_path = Path(args.input_dir).expanduser()
    if not codebook_path.is_file():
        raise FileNotFoundError(f"AMOS codebook not found: {codebook_path}")
    if not dataset_json_path.is_file():
        raise FileNotFoundError(f"AMOS dataset.json not found: {dataset_json_path}")
    if not args.skip_prediction and not input_dir_path.is_dir():
        raise FileNotFoundError(f"AMOS prediction input directory not found: {input_dir_path}")

    here = Path(__file__).resolve().parent
    output_root = Path(args.output_root)
    subprocess_env = build_subprocess_env(args)
    inferred_model_folder = args.model_folder or infer_model_folder_from_output_root(output_root)
    if inferred_model_folder is not None and args.model_folder is None:
        print(f"Inferred --model_folder from --output_root: {inferred_model_folder}", flush=True)
    if inferred_model_folder is None:
        print(
            "WARNING: Could not infer --model_folder from --output_root. The prediction script will use nnU-Net "
            "dataset/trainer/plans resolution, which can be wrong if Dataset218 is duplicated in another nnU-Net root. "
            "Passing --model_folder is strongly recommended.",
            flush=True,
        )

    run_dir = output_root / args.run_name
    pred_dir = run_dir / "01_prediction"
    decode_dir = run_dir / "02_decode"
    eval_dir = run_dir / "03_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_prediction:
        cmd = [
            sys.executable,
            str(here / "hbc_sem9_predict_binary_maps_nnunet.py"),
            "--input_dir",
            args.input_dir,
            "--output_dir",
            str(pred_dir),
            "--dataset_id",
            str(args.dataset_id),
            "--trainer",
            args.trainer,
            "--plans_identifier",
            args.plans_identifier,
            "--configuration",
            args.configuration,
            "--folds",
            args.folds,
            "--checkpoint_name",
            args.checkpoint_name,
            "--hbc_patch_size",
            args.hbc_patch_size,
            "--hbc_batch_size",
            str(args.hbc_batch_size),
            "--device",
            args.device,
            "--tile_step_size",
            str(args.tile_step_size),
            "--perform_everything_on_device",
            args.perform_everything_on_device,
            "--threshold",
            str(args.threshold),
            "--num_processes_preprocessing",
            str(args.num_processes_preprocessing),
            "--num_processes_segmentation_export",
            str(args.num_processes_segmentation_export),
        ]
        if inferred_model_folder:
            cmd += ["--model_folder", inferred_model_folder]
        if args.nnunet_ext_trainer:
            cmd += ["--nnunet_ext_trainer", args.nnunet_ext_trainer]
        if args.thresholds:
            cmd += ["--thresholds", args.thresholds]
        if args.disable_tta:
            cmd.append("--disable_tta")
        if args.force_channel_padding:
            cmd.append("--force_channel_padding")
        if args.legacy_batch_predict:
            cmd.append("--legacy_batch_predict")
        if args.case_ids:
            cmd += ["--case_ids", args.case_ids]
        if args.keep_tmp_nnunet:
            cmd.append("--keep_tmp_nnunet")
        if args.save_binary_nii:
            cmd.append("--save_binary_nii")
        if args.overwrite:
            cmd.append("--overwrite")
        run(cmd, env=subprocess_env)

    if not args.skip_decode:
        cmd = [
            sys.executable,
            str(here / "hbc_sem9_decode_binary_maps_to_labels.py"),
            "--binary_npz_dir",
            str(pred_dir / "binary_npz"),
            "--output_dir",
            str(decode_dir),
            "--dataset_json",
            args.dataset_json,
            "--reference_images_dir",
            args.input_dir,
            "--labels_dir",
            args.labels_dir,
            "--threshold",
            str(args.threshold),
            "--invalid_strategy",
            args.invalid_strategy,
            "--connectivity",
            str(args.connectivity),
            "--num_workers",
            str(args.num_workers),
        ]
        if args.codebook_json:
            cmd += ["--codebook_json", args.codebook_json]
        if args.category_override_csv:
            cmd += ["--category_override_csv", args.category_override_csv]
        if args.thresholds:
            cmd += ["--thresholds", args.thresholds]
        if args.no_prefer_same_group:
            cmd.append("--no_prefer_same_group")
        if args.bit_cc_min_size > 0:
            cmd += ["--bit_cc_min_size", str(args.bit_cc_min_size)]
        if args.decoded_cc:
            cmd.append("--decoded_cc")
        if args.save_binary_nii:
            cmd.append("--save_bits_nii")
        if args.save_decode_npz:
            cmd.append("--save_npz")
        if args.save_invalid_mask:
            cmd.append("--save_invalid_mask")
        run(cmd, env=subprocess_env)

    excel_path = eval_dir / f"{args.run_name}_metrics.xlsx"
    eval_was_run = False
    should_run_eval = (not args.skip_eval) and ((not args.skip_decode) or args.force_eval_after_skip_decode)
    decoded_labels_dir = decode_dir / "decoded_labels"
    labels_dir_path = Path(args.labels_dir).expanduser()
    has_ground_truth = labels_dir_path.is_dir() and (
        any(labels_dir_path.glob("*.nii.gz")) or any(labels_dir_path.glob("*.nii"))
    )
    if should_run_eval:
        if not decoded_labels_dir.is_dir() or not any(decoded_labels_dir.glob("*.nii.gz")):
            print(
                f"Skipping evaluation because no decoded prediction NIfTI files were found in {decoded_labels_dir}. "
                "Run without --skip_decode, or use --skip_eval for prediction-only debug runs.",
                flush=True,
            )
        elif not has_ground_truth:
            print(
                f"Skipping evaluation because no held-out ground-truth NIfTI files were found in {labels_dir_path}. "
                "Prediction and decoding are complete; provide --labels_dir with a labeled set that was not used "
                "for training to enable Excel metrics.",
                flush=True,
            )
        else:
            cmd = [
                sys.executable,
                str(here / "hbc_sem9_evaluate_decoded_amos.py"),
                "--pred_dir",
                str(decoded_labels_dir),
                "--labels_dir",
                args.labels_dir,
                "--dataset_json",
                args.dataset_json,
                "--decode_report_csv",
                str(decode_dir / "decode_invalid_code_report.csv"),
                "--output_xlsx",
                str(excel_path),
                "--save_csv_dir",
                str(eval_dir / "csv"),
            ]
            if args.codebook_json:
                cmd += ["--codebook_json", args.codebook_json]
            if args.category_override_csv:
                cmd += ["--category_override_csv", args.category_override_csv]
            run(cmd, env=subprocess_env)
            eval_was_run = True
    else:
        print("Skipping evaluation (--skip_eval was set or --skip_decode was set).", flush=True)

    summary = {
        "script_version": "amos_ct_v1_sem9_serial_auto_skip_eval_without_gt",
        "run_name": args.run_name,
        "dataset_id": int(args.dataset_id),
        "dataset_name": AMOS_DATASET_NAME,
        "codebook_json": str(Path(args.codebook_json).expanduser().resolve()),
        "labels_dir_has_ground_truth": bool(has_ground_truth),
        "run_dir": str(run_dir),
        "prediction_dir": str(pred_dir),
        "decode_dir": str(decode_dir),
        "excel_metrics": str(excel_path) if eval_was_run else None,
        "trainer": args.trainer,
        "model_folder": inferred_model_folder,
        "folds": args.folds,
        "checkpoint_name": args.checkpoint_name,
        "hbc_patch_size": args.hbc_patch_size,
        "hbc_batch_size": args.hbc_batch_size,
        "nnunet_ext_trainer": args.nnunet_ext_trainer,
        "legacy_batch_predict": bool(args.legacy_batch_predict),
        "case_ids": args.case_ids,
        "cuda_visible_devices": args.cuda_visible_devices,
        "skip_prediction": bool(args.skip_prediction),
        "skip_decode": bool(args.skip_decode),
        "skip_eval": bool(args.skip_eval),
        "eval_was_run": bool(eval_was_run),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "pipeline_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if eval_was_run:
        print(f"\nDone. Metrics workbook: {excel_path}", flush=True)
    else:
        print(f"\nDone. Prediction dir: {pred_dir}", flush=True)
        print(f"Decoded labels dir: {decode_dir / 'decoded_labels'}", flush=True)


if __name__ == "__main__":
    main()
