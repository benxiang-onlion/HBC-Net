#!/usr/bin/env python3
"""Convert TotalSegmentator label maps to HBC-Sem9 9-bit NPZ and evaluate bit/code quality.

This script is intended for HBC-Net semantic-9bit experiments.

Main use cases
--------------
1) Convert test labels (labelsTs) to ground-truth 9-bit NPZ files:

   python hbc_sem9_gt9_npz_and_eval4.py convert \
     --labels_dir /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs \
     --codebook_json /code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json \
     --output_dir /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs_sem9_npz \
     --axis_order zyx

2) Evaluate predicted 9-bit NPZ files against GT 9-bit NPZ files:

   python hbc_sem9_gt9_npz_and_eval4.py eval \
     --pred_npz_dir /path/to/01_prediction/binary_npz \
     --gt_npz_dir /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs_sem9_npz \
     --output_xlsx /path/to/03_eval/eval_4_sem9_bit_metrics.xlsx

3) Convert and evaluate in one command:

   python hbc_sem9_gt9_npz_and_eval4.py both \
     --labels_dir /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs \
     --codebook_json /code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json \
     --gt_npz_dir /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs_sem9_npz \
     --pred_npz_dir /path/to/01_prediction/binary_npz \
     --output_xlsx /path/to/03_eval/eval_4_sem9_bit_metrics.xlsx

Notes
-----
- HBC prediction NPZ files from the serial inference pipeline are stored in nnU-Net's
  internal array order, usually [C, Z, Y, X]. Therefore the default conversion axis_order
  is "zyx" so that GT NPZ can be compared directly to prediction NPZ.
- This script evaluates the 9 binary subtasks directly. It does not decode to 117 classes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import nibabel as nib
except Exception as e:  # pragma: no cover
    nib = None
    _NIB_IMPORT_ERROR = e
else:
    _NIB_IMPORT_ERROR = None

try:
    import pandas as pd
except Exception as e:  # pragma: no cover
    pd = None
    _PANDAS_IMPORT_ERROR = e
else:
    _PANDAS_IMPORT_ERROR = None

BIT_NAMES = [
    "root",
    "group_b0",
    "group_b1",
    "group_b2",
    "group_b3",
    "leaf_b0",
    "leaf_b1",
    "leaf_b2",
    "leaf_b3",
]
NUM_BITS = 9


def _int_to_bits(value: int, width: int) -> List[int]:
    return [(int(value) >> i) & 1 for i in reversed(range(width))]


def _binary_to_gray(value: int) -> int:
    value = int(value)
    return value ^ (value >> 1)


@dataclass
class Sem9Codebook:
    label_to_bits: Dict[int, List[int]]
    valid_code_ints: set[int]
    bit_names: List[str]
    background_label: int = 0
    ignore_label: int = -1
    num_bits: int = NUM_BITS


def load_sem9_codebook(codebook_json: Path) -> Sem9Codebook:
    cfg = json.loads(Path(codebook_json).read_text(encoding="utf-8"))
    background_label = int(cfg.get("background_label", 0))
    ignore_label = int(cfg.get("ignore_label", -1))
    group_bits = int(cfg.get("num_group_bits", 4))
    inner_bits = int(cfg.get("num_inner_bits", 4))
    num_bits = int(cfg.get("num_total_bits", 1 + group_bits + inner_bits))
    inner_encoding = str(cfg.get("inner_encoding", "gray")).lower()
    if num_bits != 9 or group_bits != 4 or inner_bits != 4:
        raise ValueError(f"Expected HBC-Sem9 1+4+4 codebook, got num_bits={num_bits}, group_bits={group_bits}, inner_bits={inner_bits}")
    if inner_encoding not in {"gray", "binary"}:
        raise ValueError(f"Unsupported inner_encoding={inner_encoding}")

    label_to_bits: Dict[int, List[int]] = {background_label: [0] * NUM_BITS}
    valid_code_ints: set[int] = {0}

    for key, item in cfg.get("label_codes", {}).items():
        lab = int(key)
        if lab == background_label:
            bits = [0] * NUM_BITS
        else:
            group = int(item["group"])
            inner = int(item["inner"])
            group_code_bits = _int_to_bits(group, 4)
            inner_code = _binary_to_gray(inner) if inner_encoding == "gray" else inner
            inner_code_bits = _int_to_bits(inner_code, 4)
            bits = [1] + group_code_bits + inner_code_bits
        label_to_bits[lab] = bits
        valid_code_ints.add(bits_to_code_int(np.asarray(bits, dtype=np.uint8)))

    return Sem9Codebook(
        label_to_bits=label_to_bits,
        valid_code_ints=valid_code_ints,
        bit_names=BIT_NAMES,
        background_label=background_label,
        ignore_label=ignore_label,
        num_bits=NUM_BITS,
    )


def bits_to_code_int(bits: np.ndarray) -> np.ndarray | int:
    """Convert MSB-first 9 bits to integer code.

    Supports shape [9] or [9, ...].
    """
    weights = (1 << np.arange(NUM_BITS - 1, -1, -1, dtype=np.uint16))
    arr = np.asarray(bits, dtype=np.uint16)
    if arr.shape[0] != NUM_BITS:
        raise ValueError(f"Expected first dimension to be 9 bits, got shape={arr.shape}")
    code = np.tensordot(weights, arr, axes=(0, 0)).astype(np.uint16)
    if code.shape == ():
        return int(code)
    return code


def normalize_case_id(path_or_name: str | Path) -> str:
    name = Path(path_or_name).name
    for suffix in [".nii.gz", ".nii", ".npz", ".pkl", ".json"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = re.sub(r"_0000$", "", name)
    name = re.sub(r"_sem9_(prob|gt|bits|target|pred)$", "", name)
    name = re.sub(r"_decoded$", "", name)
    return name


def parse_case_ids(case_ids: Optional[str]) -> Optional[set[str]]:
    if not case_ids:
        return None
    p = Path(case_ids)
    if p.exists() and p.is_file():
        items = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        items = [x.strip() for x in case_ids.split(",") if x.strip()]
    return {normalize_case_id(x) for x in items}


def list_label_files(labels_dir: Path, case_ids: Optional[set[str]] = None) -> List[Path]:
    labels_dir = Path(labels_dir)
    files = sorted(list(labels_dir.glob("*.nii.gz")) + list(labels_dir.glob("*.nii")))
    if case_ids is not None:
        files = [f for f in files if normalize_case_id(f) in case_ids]
    if not files:
        raise RuntimeError(f"No label NIfTI files found in {labels_dir}")
    return files


def labels_to_sem9_bits(seg: np.ndarray, codebook: Sem9Codebook) -> np.ndarray:
    seg = np.asarray(seg)
    unique_labels = np.unique(seg)
    missing = [int(x) for x in unique_labels if int(x) != codebook.ignore_label and int(x) not in codebook.label_to_bits]
    if missing:
        raise RuntimeError(f"Labels are present in segmentation but missing from codebook: {missing[:20]}{'...' if len(missing) > 20 else ''}")

    max_label = max(max(codebook.label_to_bits.keys()), int(unique_labels.max(initial=0)))
    table = np.zeros((max_label + 1, NUM_BITS), dtype=np.uint8)
    for lab, bits in codebook.label_to_bits.items():
        if 0 <= int(lab) <= max_label:
            table[int(lab)] = np.asarray(bits, dtype=np.uint8)

    safe = np.clip(seg.astype(np.int64, copy=False), 0, max_label)
    bits_last = table[safe]  # [..., 9]
    bits = np.moveaxis(bits_last, -1, 0).astype(np.uint8, copy=False)  # [9, ...]
    if codebook.ignore_label in unique_labels:
        bits[:, seg == codebook.ignore_label] = 0
    return bits


def load_label_nifti(path: Path) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if nib is None:
        raise RuntimeError(f"nibabel import failed: {_NIB_IMPORT_ERROR}")
    img = nib.load(str(path))
    # get_fdata would cast to float64 and waste memory. dataobj keeps memory lower.
    arr = np.asanyarray(img.dataobj)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D label NIfTI, got shape={arr.shape} for {path}")
    return arr.astype(np.int16, copy=False), tuple(int(x) for x in arr.shape)


def apply_axis_order(arr_xyz: np.ndarray, axis_order: str) -> np.ndarray:
    axis_order = axis_order.lower()
    if axis_order == "xyz":
        return arr_xyz
    if axis_order == "zyx":
        return np.transpose(arr_xyz, (2, 1, 0))
    raise ValueError(f"Unsupported axis_order={axis_order}; use xyz or zyx")


def convert_labels_to_gt_npz(
    labels_dir: Path,
    output_dir: Path,
    codebook_json: Path,
    axis_order: str = "zyx",
    case_ids: Optional[str] = None,
    overwrite: bool = False,
) -> List[dict]:
    codebook = load_sem9_codebook(Path(codebook_json))
    selected = parse_case_ids(case_ids)
    files = list_label_files(Path(labels_dir), selected)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for idx, label_file in enumerate(files, 1):
        case_id = normalize_case_id(label_file)
        out_npz = output_dir / f"{case_id}_sem9_gt.npz"
        if out_npz.exists() and not overwrite:
            rows.append({"case_id": case_id, "gt_npz": str(out_npz), "status": "exists"})
            continue

        seg_xyz, shape_xyz = load_label_nifti(label_file)
        seg = apply_axis_order(seg_xyz, axis_order)
        bits = labels_to_sem9_bits(seg, codebook)
        root_voxels = int(bits[0].sum())
        code_int = bits_to_code_int(bits)
        valid_table = np.zeros(512, dtype=np.uint8)
        valid_table[list(codebook.valid_code_ints)] = 1
        invalid_root1 = (bits[0] > 0) & (valid_table[code_int] == 0)

        np.savez_compressed(
            out_npz,
            sem9_bits=bits.astype(np.uint8, copy=False),
            bit_names=np.asarray(BIT_NAMES),
            source_label_nii=str(label_file),
            case_id=case_id,
            axis_order=np.asarray(axis_order),
            source_shape_xyz=np.asarray(shape_xyz, dtype=np.int32),
            saved_shape=np.asarray(bits.shape, dtype=np.int32),
        )
        rows.append(
            {
                "case_id": case_id,
                "gt_npz": str(out_npz),
                "status": "written",
                "source_shape_xyz": str(shape_xyz),
                "saved_shape": str(tuple(bits.shape)),
                "axis_order": axis_order,
                "gt_foreground_voxels": root_voxels,
                "gt_invalid_root1_voxels_should_be_0": int(invalid_root1.sum()),
            }
        )
        print(f"[{idx}/{len(files)}] wrote {out_npz} shape={bits.shape}")

    manifest = output_dir / "gt_sem9_manifest.csv"
    write_table(rows, manifest)
    print(f"GT Sem9 NPZ saved to: {output_dir}")
    print(f"Manifest: {manifest}")
    return rows


def load_npz_bits(path: Path, threshold: float = 0.5, prefer_bits: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    data = np.load(str(path), allow_pickle=True)
    keys = set(data.files)
    if prefer_bits and "sem9_bits" in keys:
        bits = data["sem9_bits"].astype(np.uint8, copy=False)
        prob = data["sem9_prob"].astype(np.float32, copy=False) if "sem9_prob" in keys else None
        src = "sem9_bits"
    elif "sem9_prob" in keys:
        prob = data["sem9_prob"].astype(np.float32, copy=False)
        bits = (prob >= float(threshold)).astype(np.uint8)
        src = f"sem9_prob>=threshold({threshold})"
    elif "probabilities" in keys:
        prob = data["probabilities"].astype(np.float32, copy=False)
        if prob.shape[0] > NUM_BITS:
            prob = prob[:NUM_BITS]
        bits = (prob >= float(threshold)).astype(np.uint8)
        src = f"probabilities[:9]>=threshold({threshold})"
    elif "softmax" in keys:
        prob = data["softmax"].astype(np.float32, copy=False)
        if prob.shape[0] > NUM_BITS:
            prob = prob[:NUM_BITS]
        bits = (prob >= float(threshold)).astype(np.uint8)
        src = f"softmax[:9]>=threshold({threshold})"
    elif "sem9_bits" in keys:
        bits = data["sem9_bits"].astype(np.uint8, copy=False)
        prob = None
        src = "sem9_bits"
    else:
        raise RuntimeError(f"No supported Sem9 key found in {path}; keys={sorted(keys)}")
    if bits.shape[0] != NUM_BITS:
        raise ValueError(f"Expected 9-bit first dimension in {path}, got shape={bits.shape}")
    return bits, prob, src


def try_align_bits(pred: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    if pred.shape == gt.shape:
        return pred, gt, "same"
    if pred.shape[0] != NUM_BITS or gt.shape[0] != NUM_BITS:
        raise ValueError(f"Expected [9,...] arrays, got pred={pred.shape}, gt={gt.shape}")
    # Common mismatch: [9,Z,Y,X] vs [9,X,Y,Z]
    pred_zyx_to_xyz = np.transpose(pred, (0, 3, 2, 1))
    if pred_zyx_to_xyz.shape == gt.shape:
        return pred_zyx_to_xyz, gt, "pred_zyx_to_xyz"
    gt_xyz_to_zyx = np.transpose(gt, (0, 3, 2, 1))
    if pred.shape == gt_xyz_to_zyx.shape:
        return pred, gt_xyz_to_zyx, "gt_xyz_to_zyx"
    raise ValueError(f"Shape mismatch after alignment attempts: pred={pred.shape}, gt={gt.shape}")


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else float("nan")


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    p = pred.astype(bool, copy=False)
    g = gt.astype(bool, copy=False)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(np.count_nonzero(~p & ~g))
    pred_voxels = tp + fp
    gt_voxels = tp + fn
    return {
        "dice": safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": safe_div(tp, tp + fp + fn),
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "vd": safe_div(pred_voxels - gt_voxels, gt_voxels),
        "abs_vd": abs(safe_div(pred_voxels - gt_voxels, gt_voxels)) if gt_voxels else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pred_voxels": pred_voxels,
        "gt_voxels": gt_voxels,
    }


def summarize(df, by_cols: Sequence[str], numeric_cols: Optional[List[str]] = None):
    if pd is None:
        return []
    by_cols = list(by_cols)
    if numeric_cols is None:
        numeric_cols = [c for c in df.columns if c not in set(by_cols) and np.issubdtype(df[c].dtype, np.number)]

    def summarize_group(g, base=None):
        row = dict(base or {})
        row["n"] = int(len(g))
        for col in numeric_cols:
            arr = g[col].to_numpy(dtype=float)
            row[f"mean_{col}"] = float(np.nanmean(arr)) if np.any(~np.isnan(arr)) else float("nan")
            row[f"std_{col}"] = float(np.nanstd(arr)) if np.any(~np.isnan(arr)) else float("nan")
            row[f"median_{col}"] = float(np.nanmedian(arr)) if np.any(~np.isnan(arr)) else float("nan")
        return row

    # Global summary, used for summary_code_metrics. pandas does not allow groupby([]).
    if len(by_cols) == 0:
        return [summarize_group(df)]

    rows = []
    grouped = df.groupby(by_cols, dropna=False)
    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        rows.append(summarize_group(g, {col: val for col, val in zip(by_cols, key)}))
    return rows


def find_matching_npz(directory: Path, case_id: str) -> Optional[Path]:
    candidates = [
        directory / f"{case_id}_sem9_gt.npz",
        directory / f"{case_id}_sem9_prob.npz",
        directory / f"{case_id}.npz",
    ]
    for p in candidates:
        if p.exists():
            return p
    hits = sorted(directory.glob(f"{case_id}*.npz"))
    return hits[0] if hits else None


def eval_sem9_bits(
    pred_npz_dir: Path,
    gt_npz_dir: Path,
    output_xlsx: Path,
    threshold: float = 0.5,
    case_ids: Optional[str] = None,
    prefer_pred_bits: bool = False,
    save_csv_dir: Optional[Path] = None,
    codebook_json: Optional[Path] = None,
) -> Dict[str, List[dict]]:
    selected = parse_case_ids(case_ids)
    pred_npz_dir = Path(pred_npz_dir)
    gt_npz_dir = Path(gt_npz_dir)
    pred_files = sorted(pred_npz_dir.glob("*.npz"))
    if selected is not None:
        pred_files = [p for p in pred_files if normalize_case_id(p) in selected]
    if not pred_files:
        raise RuntimeError(f"No prediction NPZ files found in {pred_npz_dir}")

    valid_table = None
    if codebook_json is not None:
        cb = load_sem9_codebook(Path(codebook_json))
        valid_table = np.zeros(512, dtype=np.uint8)
        valid_table[list(cb.valid_code_ints)] = 1

    per_case_bit: List[dict] = []
    per_case_code: List[dict] = []

    for i, pred_path in enumerate(pred_files, 1):
        case_id = normalize_case_id(pred_path)
        gt_path = find_matching_npz(gt_npz_dir, case_id)
        if gt_path is None:
            raise RuntimeError(f"No GT NPZ found for case {case_id} in {gt_npz_dir}")
        pred_bits, pred_prob, pred_source = load_npz_bits(pred_path, threshold=threshold, prefer_bits=prefer_pred_bits)
        gt_bits, _, gt_source = load_npz_bits(gt_path, threshold=0.5, prefer_bits=True)
        pred_bits, gt_bits, alignment = try_align_bits(pred_bits, gt_bits)

        print(f"[{i}/{len(pred_files)}] eval {case_id}: pred={pred_bits.shape}, gt={gt_bits.shape}, alignment={alignment}")

        for b, name in enumerate(BIT_NAMES):
            m = binary_metrics(pred_bits[b], gt_bits[b])
            row = {
                "case_id": case_id,
                "bit_index": b,
                "bit_name": name,
                "stage": "root" if b == 0 else ("group" if 1 <= b <= 4 else "leaf"),
                "pred_npz": str(pred_path),
                "gt_npz": str(gt_path),
                "pred_source": pred_source,
                "gt_source": gt_source,
                "alignment": alignment,
            }
            row.update(m)
            per_case_bit.append(row)

        gt_fg = gt_bits[0].astype(bool)
        pred_fg = pred_bits[0].astype(bool)
        union_fg = gt_fg | pred_fg

        group_exact_gt_fg = np.all(pred_bits[1:5] == gt_bits[1:5], axis=0) & gt_fg
        leaf_exact_gt_fg = np.all(pred_bits[5:9] == gt_bits[5:9], axis=0) & gt_fg
        full_exact_gt_fg = np.all(pred_bits == gt_bits, axis=0) & gt_fg
        group_exact_union_fg = np.all(pred_bits[1:5] == gt_bits[1:5], axis=0) & union_fg
        leaf_exact_union_fg = np.all(pred_bits[5:9] == gt_bits[5:9], axis=0) & union_fg
        full_exact_union_fg = np.all(pred_bits == gt_bits, axis=0) & union_fg

        pred_code = bits_to_code_int(pred_bits)
        gt_code = bits_to_code_int(gt_bits)
        pred_root1 = pred_bits[0].astype(bool)
        gt_root1 = gt_bits[0].astype(bool)

        row = {
            "case_id": case_id,
            "shape": str(tuple(pred_bits.shape)),
            "alignment": alignment,
            "threshold": float(threshold),
            "gt_foreground_voxels": int(gt_root1.sum()),
            "pred_foreground_voxels": int(pred_root1.sum()),
            "root_accuracy_all_voxels": float(np.mean(pred_bits[0] == gt_bits[0])),
            "group_exact_accuracy_on_gt_foreground": safe_div(int(group_exact_gt_fg.sum()), int(gt_fg.sum())),
            "leaf_exact_accuracy_on_gt_foreground": safe_div(int(leaf_exact_gt_fg.sum()), int(gt_fg.sum())),
            "full_9bit_exact_accuracy_on_gt_foreground": safe_div(int(full_exact_gt_fg.sum()), int(gt_fg.sum())),
            "group_exact_accuracy_on_union_foreground": safe_div(int(group_exact_union_fg.sum()), int(union_fg.sum())),
            "leaf_exact_accuracy_on_union_foreground": safe_div(int(leaf_exact_union_fg.sum()), int(union_fg.sum())),
            "full_9bit_exact_accuracy_on_union_foreground": safe_div(int(full_exact_union_fg.sum()), int(union_fg.sum())),
            "mean_hamming_error_all_voxels": float(np.mean(np.abs(pred_bits.astype(np.int16) - gt_bits.astype(np.int16)))),
            "mean_hamming_error_on_gt_foreground": float(np.mean(np.abs(pred_bits[:, gt_fg].astype(np.int16) - gt_bits[:, gt_fg].astype(np.int16)))) if int(gt_fg.sum()) else float("nan"),
            "code_exact_accuracy_all_voxels": float(np.mean(pred_code == gt_code)),
            "code_exact_accuracy_on_gt_foreground": safe_div(int(np.count_nonzero((pred_code == gt_code) & gt_fg)), int(gt_fg.sum())),
        }
        if valid_table is not None:
            pred_valid = valid_table[pred_code] > 0
            invalid_all = ~pred_valid
            invalid_root1 = pred_root1 & invalid_all
            row.update(
                {
                    "invalid_code_rate_all_voxels": float(np.mean(invalid_all)),
                    "invalid_code_rate_pred_root1_denominator_all_voxels": float(np.mean(invalid_root1)),
                    "invalid_code_rate_among_pred_foreground": safe_div(int(invalid_root1.sum()), int(pred_root1.sum())),
                    "num_invalid_code_voxels_all": int(invalid_all.sum()),
                    "num_invalid_code_voxels_pred_root1": int(invalid_root1.sum()),
                }
            )
        per_case_code.append(row)

    if pd is None:
        raise RuntimeError(f"pandas import failed: {_PANDAS_IMPORT_ERROR}")

    df_bit = pd.DataFrame(per_case_bit)
    df_code = pd.DataFrame(per_case_code)
    summary_bit = pd.DataFrame(summarize(df_bit, ["bit_index", "bit_name", "stage"], ["dice", "iou", "precision", "recall", "vd", "abs_vd", "pred_voxels", "gt_voxels"]))
    summary_stage = pd.DataFrame(summarize(df_bit, ["stage"], ["dice", "iou", "precision", "recall", "vd", "abs_vd", "pred_voxels", "gt_voxels"]))
    summary_code = pd.DataFrame(summarize(df_code, [], [c for c in df_code.columns if c not in {"case_id", "shape", "alignment"} and np.issubdtype(df_code[c].dtype, np.number)]))

    output_xlsx = Path(output_xlsx)
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        df_bit.to_excel(writer, sheet_name="per_case_bit_metrics", index=False)
        summary_bit.to_excel(writer, sheet_name="summary_bit_metrics", index=False)
        df_code.to_excel(writer, sheet_name="per_case_code_metrics", index=False)
        summary_stage.to_excel(writer, sheet_name="summary_stage_metrics", index=False)
        summary_code.to_excel(writer, sheet_name="summary_code_metrics", index=False)
    print(f"Eval-4 Sem9 bit/code workbook saved to: {output_xlsx}")

    if save_csv_dir is not None:
        save_csv_dir = Path(save_csv_dir)
        save_csv_dir.mkdir(parents=True, exist_ok=True)
        df_bit.to_csv(save_csv_dir / "per_case_bit_metrics.csv", index=False)
        summary_bit.to_csv(save_csv_dir / "summary_bit_metrics.csv", index=False)
        df_code.to_csv(save_csv_dir / "per_case_code_metrics.csv", index=False)
        summary_stage.to_csv(save_csv_dir / "summary_stage_metrics.csv", index=False)
        summary_code.to_csv(save_csv_dir / "summary_code_metrics.csv", index=False)
        print(f"CSV backups saved to: {save_csv_dir}")

    return {
        "per_case_bit_metrics": per_case_bit,
        "per_case_code_metrics": per_case_code,
    }


def write_table(rows: List[dict], out_csv: Path) -> None:
    if pd is None:
        # Minimal CSV fallback
        if not rows:
            out_csv.write_text("", encoding="utf-8")
            return
        cols = sorted({k for r in rows for k in r.keys()})
        lines = [",".join(cols)]
        for r in rows:
            lines.append(",".join(str(r.get(c, "")).replace(",", ";") for c in cols))
        out_csv.write_text("\n".join(lines), encoding="utf-8")
        return
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert labelsTs to HBC-Sem9 GT NPZ and evaluate predicted 9-bit NPZ files.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("convert", help="Convert label NIfTI files to GT Sem9 NPZ files.")
    pc.add_argument("--labels_dir", required=True, type=Path)
    pc.add_argument("--codebook_json", required=True, type=Path)
    pc.add_argument("--output_dir", required=True, type=Path)
    pc.add_argument("--axis_order", choices=["zyx", "xyz"], default="zyx", help="Save GT bits in zyx to match HBC prediction NPZ, or xyz to match NIfTI native array order.")
    pc.add_argument("--case_ids", default=None, help="Comma-separated case ids or path to text file.")
    pc.add_argument("--overwrite", action="store_true")

    pe = sub.add_parser("eval", help="Evaluate prediction Sem9 NPZ files against GT Sem9 NPZ files.")
    pe.add_argument("--pred_npz_dir", required=True, type=Path)
    pe.add_argument("--gt_npz_dir", required=True, type=Path)
    pe.add_argument("--output_xlsx", required=True, type=Path)
    pe.add_argument("--threshold", type=float, default=0.5)
    pe.add_argument("--case_ids", default=None, help="Comma-separated case ids or path to text file.")
    pe.add_argument("--prefer_pred_bits", action="store_true", help="Use sem9_bits from prediction NPZ if present instead of thresholding sem9_prob.")
    pe.add_argument("--save_csv_dir", type=Path, default=None)
    pe.add_argument("--codebook_json", type=Path, default=None, help="Optional, needed for invalid-code metrics.")

    pb = sub.add_parser("both", help="Convert GT labels and evaluate predictions.")
    pb.add_argument("--labels_dir", required=True, type=Path)
    pb.add_argument("--codebook_json", required=True, type=Path)
    pb.add_argument("--gt_npz_dir", required=True, type=Path)
    pb.add_argument("--pred_npz_dir", required=True, type=Path)
    pb.add_argument("--output_xlsx", required=True, type=Path)
    pb.add_argument("--axis_order", choices=["zyx", "xyz"], default="zyx")
    pb.add_argument("--threshold", type=float, default=0.5)
    pb.add_argument("--case_ids", default=None)
    pb.add_argument("--prefer_pred_bits", action="store_true")
    pb.add_argument("--save_csv_dir", type=Path, default=None)
    pb.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.cmd == "convert":
        convert_labels_to_gt_npz(
            labels_dir=args.labels_dir,
            output_dir=args.output_dir,
            codebook_json=args.codebook_json,
            axis_order=args.axis_order,
            case_ids=args.case_ids,
            overwrite=args.overwrite,
        )
    elif args.cmd == "eval":
        eval_sem9_bits(
            pred_npz_dir=args.pred_npz_dir,
            gt_npz_dir=args.gt_npz_dir,
            output_xlsx=args.output_xlsx,
            threshold=args.threshold,
            case_ids=args.case_ids,
            prefer_pred_bits=args.prefer_pred_bits,
            save_csv_dir=args.save_csv_dir,
            codebook_json=args.codebook_json,
        )
    elif args.cmd == "both":
        convert_labels_to_gt_npz(
            labels_dir=args.labels_dir,
            output_dir=args.gt_npz_dir,
            codebook_json=args.codebook_json,
            axis_order=args.axis_order,
            case_ids=args.case_ids,
            overwrite=args.overwrite,
        )
        eval_sem9_bits(
            pred_npz_dir=args.pred_npz_dir,
            gt_npz_dir=args.gt_npz_dir,
            output_xlsx=args.output_xlsx,
            threshold=args.threshold,
            case_ids=args.case_ids,
            prefer_pred_bits=args.prefer_pred_bits,
            save_csv_dir=args.save_csv_dir,
            codebook_json=args.codebook_json,
        )
    else:
        raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
