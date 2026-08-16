#!/usr/bin/env python
from __future__ import annotations

"""Evaluate decoded HBC-Sem9 AMOS-CT predictions against held-out labels.

Outputs one Excel workbook with:
  - per_case_class_metrics
  - summary_class_metrics
  - per_case_category_metrics
  - summary_category_metrics using corrected GT-present mean Dice
  - summary_category_strict where absent-GT false positives count as 0 but absent-absent is ignored
  - absent_class_fp_summary for false positives in classes absent from GT
  - absent-FP threshold policy: if GT is absent and Pred has < threshold FP voxels, Dice is NaN/excluded
  - case_summary
  - invalid_code_report, if a decode report CSV is provided

Metrics include Dice, IoU, precision, recall, signed VD=(pred-gt)/gt,
absolute VD, TP/FP/FN, and voxel counts.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from itertools import permutations

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import nibabel as nib
except Exception as e:  # pragma: no cover
    raise RuntimeError("nibabel is required for evaluation") from e

from hbc_sem9_test_utils import (
    find_case_file,
    load_hbc_sem9_codebook,
    normalize_case_id,
    safe_mean,
    safe_std,
)

AMOS_GROUP_TO_CATEGORY = {
    0: "Solid Organs",
    1: "Digestive/Biliary",
    2: "Vessels",
    3: "Pelvic Organs",
}
REQUESTED_CATEGORIES = ["Solid Organs", "Digestive/Biliary", "Vessels", "Pelvic Organs"]
SUMMARY_CATEGORIES = REQUESTED_CATEGORIES + ["Overall"]


def read_nii(path: str | Path) -> np.ndarray:
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr.astype(np.int16, copy=False)


def align_prediction_to_gt_shape(pred: np.ndarray, gt: np.ndarray, case_id: str) -> Tuple[np.ndarray, str]:
    """Align prediction array shape to GT when decoded NIfTI was saved in ZYX order.

    Preferred fix is in the decoder, but this fallback makes evaluation robust
    for already-decoded files. It only applies pure axis permutations; it does
    not resample or otherwise alter voxel values.
    """
    if tuple(pred.shape) == tuple(gt.shape):
        return pred, "none"
    if pred.ndim == gt.ndim == 3 and tuple(pred.shape[::-1]) == tuple(gt.shape):
        aligned = pred.transpose(2, 1, 0)
        print(f"[HBC eval] orientation fallback for {case_id}: pred {tuple(pred.shape)} -> {tuple(aligned.shape)} using zyx_to_xyz")
        return aligned, "zyx_to_xyz"
    if pred.ndim == gt.ndim:
        for perm in permutations(range(pred.ndim)):
            if perm == tuple(range(pred.ndim)):
                continue
            aligned = pred.transpose(perm)
            if tuple(aligned.shape) == tuple(gt.shape):
                print(f"[HBC eval] orientation fallback for {case_id}: pred {tuple(pred.shape)} -> {tuple(aligned.shape)} using perm={perm}")
                return aligned, "perm_" + "".join(map(str, perm))
    return pred, "unmatched"


def _metric_from_counts(tp: int, fp: int, fn: int, pred_voxels: int, gt_voxels: int) -> Dict[str, float]:
    dice_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn
    precision_den = tp + fp
    recall_den = tp + fn
    if gt_voxels > 0:
        vd = (pred_voxels - gt_voxels) / gt_voxels
        abs_vd = abs(pred_voxels - gt_voxels) / gt_voxels
    elif pred_voxels > 0:
        vd = float("inf")
        abs_vd = float("inf")
    else:
        vd = float("nan")
        abs_vd = float("nan")
    return {
        "dice": float(2 * tp / dice_den) if dice_den > 0 else float("nan"),
        "iou": float(tp / iou_den) if iou_den > 0 else float("nan"),
        "precision": float(tp / precision_den) if precision_den > 0 else float("nan"),
        "recall": float(tp / recall_den) if recall_den > 0 else float("nan"),
        "vd": float(vd),
        "abs_vd": float(abs_vd),
    }


def compute_case_class_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    case_id: str,
    labels: Sequence[int],
    label_payload: Mapping[int, Dict[str, Any]],
    absent_fp_ignore_threshold: int = 100,
) -> List[Dict[str, Any]]:
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch for {case_id}: pred={pred.shape}, gt={gt.shape}")
    max_label = int(max(max(labels), int(pred.max()), int(gt.max()))) if labels else int(max(int(pred.max()), int(gt.max())))
    valid = gt >= 0
    p = np.clip(pred[valid].astype(np.int64), 0, max_label)
    g = np.clip(gt[valid].astype(np.int64), 0, max_label)
    n = max_label + 1
    conf = np.bincount(g * n + p, minlength=n * n).reshape(n, n)
    rows: List[Dict[str, Any]] = []
    for lab in labels:
        lab = int(lab)
        if lab == 0:
            continue
        tp = int(conf[lab, lab]) if lab < n else 0
        fp = int(conf[:, lab].sum() - tp) if lab < n else 0
        fn = int(conf[lab, :].sum() - tp) if lab < n else 0
        pred_voxels = int(conf[:, lab].sum()) if lab < n else 0
        gt_voxels = int(conf[lab, :].sum()) if lab < n else 0
        info = label_payload.get(lab, {"name": f"label_{lab}", "group": -1, "inner": -1, "category": "Solid Organs"})
        present_in_gt = bool(gt_voxels > 0)
        present_in_pred = bool(pred_voxels > 0)
        if present_in_gt:
            presence_state = "gt_present"
        elif present_in_pred:
            presence_state = "gt_absent_pred_present"
        else:
            presence_state = "gt_absent_pred_absent"

        metrics = _metric_from_counts(tp, fp, fn, pred_voxels, gt_voxels)

        # Averaging policy for absent-GT classes:
        #   GT absent, Pred absent              -> NaN / excluded
        #   GT absent, Pred present, FP < thr   -> NaN / excluded as tiny absent-class FP
        #   GT absent, Pred present, FP >= thr  -> 0 / penalized as real absent-class FP
        #   GT present                          -> normal Dice/IoU
        absent_fp_voxels = int(pred_voxels) if (not present_in_gt and present_in_pred) else 0
        absent_fp_ignored_by_threshold = bool((not present_in_gt) and present_in_pred and absent_fp_voxels < int(absent_fp_ignore_threshold))
        absent_fp_penalized_by_threshold = bool((not present_in_gt) and present_in_pred and absent_fp_voxels >= int(absent_fp_ignore_threshold))
        if present_in_gt:
            dice_for_mean = metrics["dice"]
            iou_for_mean = metrics["iou"]
            absent_fp_policy = "gt_present"
        elif not present_in_pred:
            dice_for_mean = float("nan")
            iou_for_mean = float("nan")
            absent_fp_policy = "gt_absent_pred_absent_ignore"
        elif absent_fp_ignored_by_threshold:
            dice_for_mean = float("nan")
            iou_for_mean = float("nan")
            absent_fp_policy = f"gt_absent_pred_present_fp_lt_{int(absent_fp_ignore_threshold)}_ignore"
        else:
            dice_for_mean = 0.0
            iou_for_mean = 0.0
            absent_fp_policy = f"gt_absent_pred_present_fp_ge_{int(absent_fp_ignore_threshold)}_penalize"

        row: Dict[str, Any] = {
            "case_id": case_id,
            "label": lab,
            "name": info["name"],
            "category": info["category"],
            "group": info.get("group", -1),
            "inner": info.get("inner", -1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_voxels": pred_voxels,
            "gt_voxels": gt_voxels,
            "present_in_gt": present_in_gt,
            "present_in_pred": present_in_pred,
            "presence_state": presence_state,
            "absent_fp_ignore_threshold": int(absent_fp_ignore_threshold),
            "absent_fp_voxels": absent_fp_voxels,
            "absent_fp_ignored_by_threshold": absent_fp_ignored_by_threshold,
            "absent_fp_penalized_by_threshold": absent_fp_penalized_by_threshold,
            "absent_fp_policy": absent_fp_policy,
        }
        row.update(metrics)
        # Preserve raw overlap, then replace report Dice/IoU with the selected averaging policy.
        row["dice_raw"] = metrics["dice"]
        row["iou_raw"] = metrics["iou"]
        row["dice"] = dice_for_mean
        row["iou"] = iou_for_mean
        # Explicit averaging conventions:
        # - dice_strict: thresholded absent-FP diagnostic; absent-absent and tiny absent-FP are NaN.
        # - dice_gt_present: only cases/classes with GT > 0 contribute to mean Dice.
        row["dice_strict"] = dice_for_mean
        row["dice_gt_present"] = metrics["dice"] if present_in_gt else float("nan")
        row["iou_strict"] = iou_for_mean
        row["iou_gt_present"] = metrics["iou"] if present_in_gt else float("nan")
        rows.append(row)
    return rows


def summarize_class_metrics(per_case_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for lab, g in per_case_df.groupby("label", sort=True):
        tp = int(g["tp"].sum())
        fp = int(g["fp"].sum())
        fn = int(g["fn"].sum())
        pred_voxels = int(g["pred_voxels"].sum())
        gt_voxels = int(g["gt_voxels"].sum())
        pooled = _metric_from_counts(tp, fp, fn, pred_voxels, gt_voxels)
        dice_values = g["dice"].to_numpy(dtype=float)
        valid_dice = dice_values[~np.isnan(dice_values)]
        row: Dict[str, Any] = {
            "label": int(lab),
            "name": str(g["name"].iloc[0]),
            "category": str(g["category"].iloc[0]),
            "group": int(g["group"].iloc[0]),
            "inner": int(g["inner"].iloc[0]),
            "n_cases_total": int(len(g)),
            "n_cases_gt_present": int(g["present_in_gt"].sum()),
            "n_cases_pred_present": int(g["present_in_pred"].sum()),
            "n_cases_gt_absent_pred_present": int((~g["present_in_gt"] & g["present_in_pred"]).sum()),
            "n_cases_gt_absent_pred_present_ignored_lt_threshold": int(g.get("absent_fp_ignored_by_threshold", pd.Series(False, index=g.index)).sum()),
            "n_cases_gt_absent_pred_present_penalized_ge_threshold": int(g.get("absent_fp_penalized_by_threshold", pd.Series(False, index=g.index)).sum()),
            "n_cases_gt_absent_pred_absent": int((~g["present_in_gt"] & ~g["present_in_pred"]).sum()),
            # Correct default for reporting class Dice: average only over GT-present cases.
            "mean_dice": safe_mean(g["dice_gt_present"]),
            "std_dice": safe_std(g["dice_gt_present"]),
            "median_dice": float(np.nanmedian(g["dice_gt_present"].to_numpy(dtype=float))) if np.isfinite(g["dice_gt_present"].to_numpy(dtype=float)).any() else float("nan"),
            "mean_dice_gt_present": safe_mean(g["dice_gt_present"]),
            "mean_dice_strict": safe_mean(g["dice_strict"]),
            "mean_iou": safe_mean(g["iou_gt_present"]),
            "mean_iou_gt_present": safe_mean(g["iou_gt_present"]),
            "mean_iou_strict": safe_mean(g["iou_strict"]),
            "mean_precision": safe_mean(g.loc[g["present_in_gt"], "precision"]),
            "mean_recall": safe_mean(g.loc[g["present_in_gt"], "recall"]),
            "mean_vd": safe_mean(g.loc[g["present_in_gt"], "vd"].replace([np.inf, -np.inf], np.nan)),
            "mean_abs_vd": safe_mean(g.loc[g["present_in_gt"], "abs_vd"].replace([np.inf, -np.inf], np.nan)),
            "absent_fp_voxels": int(g["absent_fp_voxels"].sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_voxels": pred_voxels,
            "gt_voxels": gt_voxels,
        }
        row.update({f"pooled_{k}": v for k, v in pooled.items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["category", "label"])

def summarize_per_case_category(per_case_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for case_id, case_df in per_case_df.groupby("case_id", sort=True):
        for category in REQUESTED_CATEGORIES:
            sub = case_df[case_df["category"] == category]
            if sub.empty:
                continue
            rows.append(_category_row_from_df(sub, category=category, case_id=case_id))
        rows.append(_category_row_from_df(case_df, category="Overall", case_id=case_id))
    return pd.DataFrame(rows)


def summarize_category(summary_class_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for category in REQUESTED_CATEGORIES:
        sub = summary_class_df[summary_class_df["category"] == category]
        if not sub.empty:
            rows.append(_category_row_from_class_summary(sub, category))
    rows.append(_category_row_from_class_summary(summary_class_df, "Overall"))
    return pd.DataFrame(rows)


def _category_row_from_df(df: pd.DataFrame, category: str, case_id: str) -> Dict[str, Any]:
    tp = int(df["tp"].sum())
    fp = int(df["fp"].sum())
    fn = int(df["fn"].sum())
    pred_voxels = int(df["pred_voxels"].sum())
    gt_voxels = int(df["gt_voxels"].sum())
    pooled = _metric_from_counts(tp, fp, fn, pred_voxels, gt_voxels)
    gt_present = df[df["present_in_gt"]]
    absent_fp = df[(~df["present_in_gt"]) & (df["present_in_pred"])]
    absent_absent = df[(~df["present_in_gt"]) & (~df["present_in_pred"])]
    return {
        "case_id": case_id,
        "category": category,
        "n_labels_total": int(df["label"].nunique()),
        "n_labels_gt_present": int(gt_present["label"].nunique()),
        "n_labels_gt_absent_pred_present": int(absent_fp["label"].nunique()),
        "n_labels_gt_absent_pred_present_ignored_lt_threshold": int(absent_fp.loc[absent_fp.get("absent_fp_ignored_by_threshold", pd.Series(False, index=absent_fp.index)), "label"].nunique()) if not absent_fp.empty else 0,
        "n_labels_gt_absent_pred_present_penalized_ge_threshold": int(absent_fp.loc[absent_fp.get("absent_fp_penalized_by_threshold", pd.Series(False, index=absent_fp.index)), "label"].nunique()) if not absent_fp.empty else 0,
        "n_labels_gt_absent_pred_absent": int(absent_absent["label"].nunique()),
        # Corrected default: only GT-present classes contribute to mean Dice.
        "mean_dice": safe_mean(gt_present["dice"]),
        "mean_dice_gt_present": safe_mean(gt_present["dice"]),
        # Strict diagnostic: absent-GT/pred-present contributes 0; absent-absent is ignored.
        "mean_dice_strict": safe_mean(df["dice_strict"]),
        "mean_iou": safe_mean(gt_present["iou"]),
        "mean_iou_gt_present": safe_mean(gt_present["iou"]),
        "mean_iou_strict": safe_mean(df["iou_strict"]),
        "mean_precision": safe_mean(gt_present["precision"]),
        "mean_recall": safe_mean(gt_present["recall"]),
        "mean_vd": safe_mean(gt_present["vd"].replace([np.inf, -np.inf], np.nan)),
        "mean_abs_vd": safe_mean(gt_present["abs_vd"].replace([np.inf, -np.inf], np.nan)),
        "absent_fp_voxels": int(absent_fp["pred_voxels"].sum()) if not absent_fp.empty else 0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_voxels": pred_voxels,
        "gt_voxels": gt_voxels,
        **{f"pooled_{k}": v for k, v in pooled.items()},
    }

def _category_row_from_class_summary(df: pd.DataFrame, category: str) -> Dict[str, Any]:
    tp = int(df["tp"].sum())
    fp = int(df["fp"].sum())
    fn = int(df["fn"].sum())
    pred_voxels = int(df["pred_voxels"].sum())
    gt_voxels = int(df["gt_voxels"].sum())
    pooled = _metric_from_counts(tp, fp, fn, pred_voxels, gt_voxels)
    gt_present_classes = df[df["n_cases_gt_present"] > 0]
    absent_fp_classes = df[(df["n_cases_gt_present"] == 0) & (df["n_cases_pred_present"] > 0)]
    absent_fp_penalized_classes = df[(df["n_cases_gt_present"] == 0) & (df.get("n_cases_gt_absent_pred_present_penalized_ge_threshold", 0) > 0)]
    absent_fp_ignored_classes = df[(df["n_cases_gt_present"] == 0) & (df.get("n_cases_gt_absent_pred_present_ignored_lt_threshold", 0) > 0) & (df.get("n_cases_gt_absent_pred_present_penalized_ge_threshold", 0) == 0)]
    absent_absent_classes = df[(df["n_cases_gt_present"] == 0) & (df["n_cases_pred_present"] == 0)]
    return {
        "category": category,
        "n_labels_total": int(df["label"].nunique()),
        "n_labels_gt_present_any": int(gt_present_classes["label"].nunique()),
        "n_labels_gt_absent_pred_present_any": int(absent_fp_classes["label"].nunique()),
        "n_labels_gt_absent_pred_present_ignored_lt_threshold_any": int(absent_fp_ignored_classes["label"].nunique()),
        "n_labels_gt_absent_pred_present_penalized_ge_threshold_any": int(absent_fp_penalized_classes["label"].nunique()),
        "n_labels_gt_absent_pred_absent_all": int(absent_absent_classes["label"].nunique()),
        # Corrected default: mean over classes that are present in GT at least once.
        "mean_class_dice": safe_mean(gt_present_classes["mean_dice_gt_present"]),
        "std_class_dice": safe_std(gt_present_classes["mean_dice_gt_present"]),
        "mean_class_dice_gt_present": safe_mean(gt_present_classes["mean_dice_gt_present"]),
        # Strict diagnostic: absent-GT/pred-present classes can contribute 0, absent-absent are NaN/ignored.
        "mean_class_dice_strict": safe_mean(df["mean_dice_strict"]),
        "mean_class_iou": safe_mean(gt_present_classes["mean_iou_gt_present"]),
        "mean_class_iou_gt_present": safe_mean(gt_present_classes["mean_iou_gt_present"]),
        "mean_class_iou_strict": safe_mean(df["mean_iou_strict"]),
        "mean_class_precision": safe_mean(gt_present_classes["mean_precision"]),
        "mean_class_recall": safe_mean(gt_present_classes["mean_recall"]),
        "mean_class_vd": safe_mean(gt_present_classes["mean_vd"].replace([np.inf, -np.inf], np.nan)),
        "mean_class_abs_vd": safe_mean(gt_present_classes["mean_abs_vd"].replace([np.inf, -np.inf], np.nan)),
        "absent_fp_voxels": int(df["absent_fp_voxels"].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_voxels": pred_voxels,
        "gt_voxels": gt_voxels,
        **{f"pooled_{k}": v for k, v in pooled.items()},
    }

def case_summary(per_case_category_df: pd.DataFrame) -> pd.DataFrame:
    overall = per_case_category_df[per_case_category_df["category"] == "Overall"].copy()
    return overall.sort_values("case_id")


def summarize_absent_class_fp(per_case_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize classes that were absent from GT but predicted as nonzero.

    These should not be averaged as ordinary Dice classes, but they are useful
    false-positive diagnostics.
    """
    sub = per_case_df[(~per_case_df["present_in_gt"]) & (per_case_df["present_in_pred"])].copy()
    if sub.empty:
        return pd.DataFrame(columns=[
            "case_id", "category", "label", "name", "pred_voxels", "fp", "presence_state"
        ])
    cols = [
        "case_id", "category", "label", "name", "group", "inner", "pred_voxels", "fp",
        "absent_fp_ignore_threshold", "absent_fp_ignored_by_threshold",
        "absent_fp_penalized_by_threshold", "absent_fp_policy", "presence_state"
    ]
    cols = [c for c in cols if c in sub.columns]
    return sub[cols].sort_values(["case_id", "category", "pred_voxels"], ascending=[True, True, False])


def read_decode_report(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    p = Path(path)
    if not p.is_file():
        return pd.DataFrame()
    return pd.read_csv(p)


def write_excel(
    path: Path,
    per_case_df: pd.DataFrame,
    summary_class_df: pd.DataFrame,
    per_case_category_df: pd.DataFrame,
    summary_category_df: pd.DataFrame,
    case_summary_df: pd.DataFrame,
    absent_fp_df: pd.DataFrame,
    invalid_df: pd.DataFrame,
    config: Dict[str, Any],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        per_case_df.to_excel(writer, sheet_name="per_case_class_metrics", index=False)
        summary_class_df.to_excel(writer, sheet_name="summary_class_metrics", index=False)
        per_case_category_df.to_excel(writer, sheet_name="per_case_category", index=False)
        summary_category_df.to_excel(writer, sheet_name="summary_category", index=False)
        case_summary_df.to_excel(writer, sheet_name="case_summary", index=False)
        if not absent_fp_df.empty:
            absent_fp_df.to_excel(writer, sheet_name="absent_class_fp", index=False)
        if not invalid_df.empty:
            invalid_df.to_excel(writer, sheet_name="invalid_code_report", index=False)
        pd.DataFrame([config]).to_excel(writer, sheet_name="config", index=False)

        # Freeze header row and set basic widths.
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                letter = col[0].column_letter
                max_len = min(max(len(str(cell.value)) if cell.value is not None else 0 for cell in col), 48)
                ws.column_dimensions[letter].width = max(10, max_len + 2)


def main():
    ap = argparse.ArgumentParser(description="Evaluate decoded HBC-Sem9 predictions against held-out AMOS-CT labels.")
    ap.add_argument("--pred_dir", required=True, help="Folder containing decoded label NIfTI files, usually decode_output/decoded_labels")
    project_root = Path(__file__).resolve().parent.parent
    nnunet_raw_root = Path(os.environ.get("nnUNet_raw", "/code/hbcnet/data/nnUNet_raw"))
    amos_dataset_dir = nnunet_raw_root / "Dataset218_AMOS2022_postChallenge_task1"
    ap.add_argument("--labels_dir", default=str(amos_dataset_dir / "labelsTs"))
    ap.add_argument("--codebook_json", default=str(project_root / "configs" / "amos2022_task1_semantic9_144_gray_codebook.json"))
    ap.add_argument("--dataset_json", default=str(amos_dataset_dir / "dataset.json"))
    ap.add_argument("--category_override_csv", default=None)
    ap.add_argument("--decode_report_csv", default=None)
    ap.add_argument("--output_xlsx", required=True)
    ap.add_argument("--save_csv_dir", default=None)
    ap.add_argument(
        "--absent_fp_ignore_threshold",
        type=int,
        default=100,
        help="For classes absent from GT, if predicted/FP voxels are below this threshold, record Dice as NaN and exclude from mean Dice. If >= threshold, penalize as Dice=0 in strict diagnostics.",
    )
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    labels_dir = Path(args.labels_dir)
    codebook_json = args.codebook_json if args.codebook_json and Path(args.codebook_json).is_file() else None
    _, label_infos, codebook_meta = load_hbc_sem9_codebook(
        codebook_json=codebook_json,
        dataset_json=args.dataset_json,
        category_override_csv=args.category_override_csv,
    )
    labels = sorted([int(lab) for lab in label_infos.keys() if int(lab) > 0])
    label_payload: Dict[int, Dict[str, Any]] = {}
    for k, v in label_infos.items():
        group = int(v.group)
        # Preserve an explicit CSV override; otherwise use AMOS codebook groups.
        category = v.category if args.category_override_csv else AMOS_GROUP_TO_CATEGORY.get(group, "Other")
        label_payload[int(k)] = {
            "name": v.name,
            "group": group,
            "inner": int(v.inner),
            "category": category,
        }

    pred_files = sorted(pred_dir.glob("*.nii.gz")) + sorted(pred_dir.glob("*.nii"))
    # This folder contains decoded labels only. Do not discard names ending in
    # _0000: AMOS has a legitimate case id amos_0000.
    if not pred_files:
        raise RuntimeError(f"No prediction NIfTI files found in {pred_dir}")

    all_rows: List[Dict[str, Any]] = []
    missing_labels: List[str] = []
    for pred_path in tqdm(pred_files, desc="Evaluate decoded labels"):
        case_id = normalize_case_id(pred_path)
        gt_path = find_case_file(labels_dir, case_id, ["{case_id}.nii.gz", "{case_id}.nii"])
        if gt_path is None:
            missing_labels.append(case_id)
            continue
        pred = read_nii(pred_path)
        gt = read_nii(gt_path)
        pred, orient_note = align_prediction_to_gt_shape(pred, gt, case_id)
        all_rows.extend(compute_case_class_metrics(pred, gt, case_id, labels, label_payload, args.absent_fp_ignore_threshold))

    if not all_rows:
        raise RuntimeError(f"No cases evaluated. Missing labels for cases: {missing_labels[:10]}")

    per_case_df = pd.DataFrame(all_rows).sort_values(["case_id", "category", "label"])
    summary_class_df = summarize_class_metrics(per_case_df)
    per_case_category_df = summarize_per_case_category(per_case_df)
    summary_category_df = summarize_category(summary_class_df)
    case_summary_df = case_summary(per_case_category_df)
    absent_fp_df = summarize_absent_class_fp(per_case_df)
    invalid_df = read_decode_report(args.decode_report_csv)

    config = {
        "pred_dir": str(pred_dir),
        "labels_dir": str(labels_dir),
        "num_prediction_files": len(pred_files),
        "num_evaluated_cases": int(per_case_df["case_id"].nunique()),
        "num_missing_labels": len(missing_labels),
        "missing_labels_first10": ",".join(missing_labels[:10]),
        "num_foreground_labels": len(labels),
        "requested_categories": ",".join(SUMMARY_CATEGORIES),
        "codebook_task": codebook_meta.get("task_name", ""),
        "category_rule": "AMOS semantic groups: 0=Solid Organs, 1=Digestive/Biliary, 2=Vessels, 3=Pelvic Organs; category_override_csv takes precedence.",
        "absent_fp_ignore_threshold": int(args.absent_fp_ignore_threshold),
        "mean_dice_definition": "Corrected: mean_class_dice averages only GT-present classes. For absent-GT classes, absent prediction is NaN/excluded; predicted FP < absent_fp_ignore_threshold is also NaN/excluded; predicted FP >= threshold is penalized as 0 only in strict diagnostics and reported in absent_class_fp.",
    }

    output_xlsx = Path(args.output_xlsx)
    write_excel(output_xlsx, per_case_df, summary_class_df, per_case_category_df, summary_category_df, case_summary_df, absent_fp_df, invalid_df, config)

    if args.save_csv_dir:
        csv_dir = Path(args.save_csv_dir)
        csv_dir.mkdir(parents=True, exist_ok=True)
        per_case_df.to_csv(csv_dir / "per_case_class_metrics.csv", index=False)
        summary_class_df.to_csv(csv_dir / "summary_class_metrics.csv", index=False)
        per_case_category_df.to_csv(csv_dir / "per_case_category_metrics.csv", index=False)
        summary_category_df.to_csv(csv_dir / "summary_category_metrics.csv", index=False)
        case_summary_df.to_csv(csv_dir / "case_summary.csv", index=False)
        absent_fp_df.to_csv(csv_dir / "absent_class_fp.csv", index=False)

    print(f"Excel metrics saved to: {output_xlsx}")
    print(f"Corrected mean_class_dice: GT-present classes only. Absent-absent classes are NaN/excluded; absent-GT tiny false positives with FP < {args.absent_fp_ignore_threshold} are also NaN/excluded; absent-GT FP >= threshold is penalized only in strict columns.")
    print(summary_category_df.to_string(index=False))


if __name__ == "__main__":
    main()
