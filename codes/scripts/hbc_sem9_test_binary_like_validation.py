#!/usr/bin/env python3
"""HBC-Sem9 test-set binary evaluation matching nnUNetTrainerHBCSem9.perform_actual_validation.

This script is designed for the test set. It compares saved HBC 9-bit prediction NPZ
files against labelsTs converted to 9-bit targets, using the same masking and TP/FP/FN
aggregation logic as perform_actual_validation:

- bit 0 (root): evaluated on valid voxels
- bits 1-8 (group/leaf): evaluated on GT foreground voxels by default
- Dice is computed from globally accumulated TP/FP/FN, not by averaging case Dice

Commands:
  convert  labelsTs/*.nii.gz -> labelsTs_sem9_npz/*.npz
  eval     pred binary_npz/*.npz + GT sem9 npz -> Excel/JSON/CSV
  both     convert then eval
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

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
STAGES = ["root"] + ["group"] * 4 + ["leaf"] * 4


class SimpleSem9Codebook:
    """Minimal Sem9 codebook loader used only for test-label -> 9-bit GT conversion.

    It reads the JSON file directly, so this script does not depend on importing
    nnunetv2.nets.hbc_semantic9_codebook_total_seg from PYTHONPATH.
    Encoding layout follows the trainer codebook: root + 4 group bits + 4 inner bits;
    inner bits are Gray-coded when inner_encoding == "gray".
    """

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg)
        self.background_label = int(cfg.get("background_label", 0))
        self.ignore_label = int(cfg.get("ignore_label", -1))
        self.num_total_bits = int(cfg.get("num_total_bits", 9))
        self.num_group_bits = int(cfg.get("num_group_bits", 4))
        self.num_inner_bits = int(cfg.get("num_inner_bits", 4))
        self.inner_encoding = str(cfg.get("inner_encoding", "gray")).lower()
        if self.num_total_bits != 1 + self.num_group_bits + self.num_inner_bits:
            raise ValueError(
                f"Invalid Sem9 config: num_total_bits={self.num_total_bits}, "
                f"expected 1+{self.num_group_bits}+{self.num_inner_bits}."
            )
        if self.inner_encoding not in {"gray", "binary"}:
            raise ValueError(f"Unsupported inner_encoding={self.inner_encoding!r}")

        self.label_to_bits: dict[int, list[int]] = {}
        for key, item in cfg.get("label_codes", {}).items():
            label = int(key)
            group = int(item["group"])
            inner = int(item["inner"])
            self.label_to_bits[label] = self._code_to_bits(label, group, inner)
        if self.background_label not in self.label_to_bits:
            self.label_to_bits[self.background_label] = [0] * self.num_total_bits

    @staticmethod
    def _int_to_bits(value: int, width: int) -> list[int]:
        return [(int(value) >> i) & 1 for i in reversed(range(width))]

    @staticmethod
    def _binary_to_gray_int(value: int) -> int:
        value = int(value)
        return value ^ (value >> 1)

    def _code_to_bits(self, label: int, group: int, inner: int) -> list[int]:
        if int(label) == self.background_label:
            return [0] * self.num_total_bits
        group_bits = self._int_to_bits(group, self.num_group_bits)
        inner_code = self._binary_to_gray_int(inner) if self.inner_encoding == "gray" else int(inner)
        inner_bits = self._int_to_bits(inner_code, self.num_inner_bits)
        return [1] + group_bits + inner_bits

    def labels_to_bits_numpy(self, seg: np.ndarray) -> np.ndarray:
        if seg.ndim >= 4 and seg.shape[0] == 1:
            raw = seg[0]
        else:
            raw = seg
        out = np.zeros((self.num_total_bits, *raw.shape), dtype=np.uint8)
        missing: list[int] = []
        for lab in np.unique(raw):
            lab_i = int(lab)
            if lab_i == self.ignore_label or lab_i < 0:
                continue
            bits = self.label_to_bits.get(lab_i)
            if bits is None:
                missing.append(lab_i)
                continue
            mask = raw == lab_i
            for b, val in enumerate(bits):
                if val:
                    out[b, mask] = 1
        if missing:
            raise RuntimeError(f"Labels found in segmentation but missing in HBC codebook: {missing}")
        return out


def load_codebook(codebook_json: str | Path):
    cfg = json.loads(Path(codebook_json).read_text(encoding="utf-8"))
    return SimpleSem9Codebook(cfg)


def load_nifti_array(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except Exception as e:
        raise RuntimeError("This script needs nibabel to read NIfTI labels. Install nibabel or use --gt_npz_dir.") from e
    arr = np.asanyarray(nib.load(str(path)).dataobj)
    return arr


def case_id_from_label_path(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    else:
        name = path.stem
    return name


def case_id_from_pred_npz(path: Path) -> str:
    name = path.name
    for suf in ("_sem9_prob.npz", "_sem9_probs.npz", "_prob.npz", "_probs.npz", ".npz"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return path.stem


def as_zyx(raw_xyz: np.ndarray, axis_order: str) -> np.ndarray:
    axis_order = axis_order.lower()
    if axis_order == "xyz":
        return raw_xyz
    if axis_order == "zyx":
        return raw_xyz.transpose(2, 1, 0)
    raise ValueError("axis_order must be 'zyx' or 'xyz'")


def convert_labels_to_gt_npz(
    labels_dir: Path,
    output_dir: Path,
    codebook_json: Path,
    axis_order: str = "zyx",
    case_ids: list[str] | None = None,
    overwrite: bool = False,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    codebook = load_codebook(codebook_json)
    label_files = sorted(labels_dir.glob("*.nii.gz"))
    if case_ids:
        case_set = set(case_ids)
        label_files = [p for p in label_files if case_id_from_label_path(p) in case_set]
    if not label_files:
        raise RuntimeError(f"No label files found in {labels_dir}")

    rows = []
    for p in tqdm(label_files, desc="Convert labelsTs to HBC-Sem9 GT NPZ"):
        cid = case_id_from_label_path(p)
        out = output_dir / f"{cid}.npz"
        if out.exists() and not overwrite:
            rows.append({"case_id": cid, "status": "exists", "output": str(out)})
            continue
        raw_xyz = load_nifti_array(p).astype(np.int16, copy=False)
        raw = as_zyx(raw_xyz, axis_order)
        bits = codebook.labels_to_bits_numpy(raw[None]).astype(np.uint8, copy=False)
        np.savez_compressed(
            out,
            target_bits=bits,
            raw_label=raw.astype(np.int16, copy=False),
            axis_order=axis_order,
            bit_names=np.asarray(BIT_NAMES),
            source_label=str(p),
        )
        rows.append({"case_id": cid, "status": "written", "output": str(out), "shape": str(tuple(bits.shape))})
    (output_dir / "convert_manifest.csv").write_text(pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
    return rows


def normalize_9c(arr: np.ndarray, key: str) -> np.ndarray:
    arr = np.asarray(arr)
    # Remove singleton batch if present: [1,9,...]
    if arr.ndim >= 5 and arr.shape[0] == 1 and arr.shape[1] == 9:
        arr = arr[0]
    # Move channel last to first if needed: [...,9]
    if arr.ndim >= 4 and arr.shape[0] != 9 and arr.shape[-1] == 9:
        arr = np.moveaxis(arr, -1, 0)
    if arr.ndim != 4 or arr.shape[0] != 9:
        raise ValueError(f"{key}: expected shape [9,Z,Y,X] or compatible, got {arr.shape}")
    return arr


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    # stable sigmoid
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def load_prediction_prob(npz_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.load(npz_path, allow_pickle=False)
    keys = set(arr.files)
    meta: dict[str, Any] = {"pred_npz": str(npz_path), "input_mode": None}

    for k in ("sem9_prob", "sem9_probs", "pred_prob", "pred_probs", "probabilities", "probs", "binary_prob", "binary_probs"):
        if k in keys:
            meta["input_mode"] = f"prob:{k}"
            return normalize_9c(arr[k], k).astype(np.float32, copy=False), meta
    for k in ("sem9_logits", "pred_logits", "logits", "binary_logits"):
        if k in keys:
            meta["input_mode"] = f"logits:{k}"
            return sigmoid_np(normalize_9c(arr[k], k)), meta

    if {"root_prob", "group_prob"}.issubset(keys) and ("leaf_prob" in keys or "inner_prob" in keys):
        leaf_key = "leaf_prob" if "leaf_prob" in keys else "inner_prob"
        root = normalize_9c(np.concatenate([arr["root_prob"], np.zeros((8, *arr["root_prob"].shape[-3:]), dtype=arr["root_prob"].dtype)], axis=0), "root_prob")[:1]
        group = np.asarray(arr["group_prob"])
        leaf = np.asarray(arr[leaf_key])
        if group.ndim >= 5 and group.shape[0] == 1: group = group[0]
        if leaf.ndim >= 5 and leaf.shape[0] == 1: leaf = leaf[0]
        meta["input_mode"] = f"separate_prob:root_prob,group_prob,{leaf_key}"
        return np.concatenate([root, group, leaf], axis=0).astype(np.float32, copy=False), meta

    raise KeyError(f"{npz_path}: no supported probability/logit key. keys={sorted(keys)}")


def load_gt_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    arr = np.load(npz_path, allow_pickle=False)
    keys = set(arr.files)
    meta: dict[str, Any] = {"gt_npz": str(npz_path)}
    for k in ("target_bits", "gt_bits", "sem9_bits", "bits"):
        if k in keys:
            bits = normalize_9c(arr[k], k).astype(np.uint8, copy=False)
            raw = None
            for rk in ("raw_label", "label", "seg", "segmentation"):
                if rk in keys:
                    raw = np.asarray(arr[rk]).astype(np.int16, copy=False)
                    break
            return bits, raw, meta
    raise KeyError(f"{npz_path}: no target_bits/gt_bits/sem9_bits/bits key. keys={sorted(keys)}")


def align_to_pred(pred: np.ndarray, gt_bits: np.ndarray, raw: np.ndarray | None):
    if gt_bits.shape == pred.shape:
        return gt_bits, raw, "same"
    candidates = [
        ("zyx_to_xyz_or_xyz_to_zyx", (0, 3, 2, 1)),
        ("swap_yx", (0, 1, 3, 2)),
        ("swap_zy", (0, 2, 1, 3)),
    ]
    for name, axes in candidates:
        g2 = gt_bits.transpose(axes)
        if g2.shape == pred.shape:
            if raw is not None:
                if name == "zyx_to_xyz_or_xyz_to_zyx":
                    raw = raw.transpose(2, 1, 0)
                elif name == "swap_yx":
                    raw = raw.transpose(0, 2, 1)
                elif name == "swap_zy":
                    raw = raw.transpose(1, 0, 2)
            return g2, raw, name
    raise ValueError(f"Cannot align shapes: pred={pred.shape}, gt={gt_bits.shape}")


def dice_iou_precision_recall(tp: float, fp: float, fn: float) -> dict[str, float]:
    dice_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn
    precision_den = tp + fp
    recall_den = tp + fn
    return {
        "dice": float(2 * tp / dice_den) if dice_den > 0 else float("nan"),
        "iou": float(tp / iou_den) if iou_den > 0 else float("nan"),
        "precision": float(tp / precision_den) if precision_den > 0 else float("nan"),
        "recall": float(tp / recall_den) if recall_den > 0 else float("nan"),
    }


def compute_case_metrics_like_validation(
    pred_prob: np.ndarray,
    gt_bits: np.ndarray,
    raw: np.ndarray | None,
    threshold: float = 0.5,
    node_mask_mode: str = "foreground",
    background_label: int = 0,
    ignore_label: int = -1,
):
    pred_bits = (pred_prob > float(threshold)).astype(np.uint8)
    if raw is not None:
        valid_mask = raw != int(ignore_label)
        foreground_mask = valid_mask & (raw != int(background_label))
    else:
        valid_mask = np.ones(gt_bits.shape[1:], dtype=bool)
        foreground_mask = gt_bits[0].astype(bool)

    case_rows = []
    tp = np.zeros(9, dtype=np.float64)
    fp = np.zeros(9, dtype=np.float64)
    fn = np.zeros(9, dtype=np.float64)
    pred_masked = np.zeros(9, dtype=np.float64)
    gt_masked = np.zeros(9, dtype=np.float64)
    pred_all = np.zeros(9, dtype=np.float64)
    gt_all = np.zeros(9, dtype=np.float64)

    for b, name in enumerate(BIT_NAMES):
        if b == 0:
            mask = valid_mask
        else:
            mask = foreground_mask if node_mask_mode == "foreground" else valid_mask
        p = pred_bits[b].astype(bool)
        t = gt_bits[b].astype(bool)
        p_m = p & mask
        t_m = t & mask
        this_tp = np.logical_and(p_m, t_m).sum(dtype=np.int64)
        this_fp = np.logical_and(p_m, np.logical_not(t_m)).sum(dtype=np.int64)
        this_fn = np.logical_and(np.logical_not(p_m), t_m).sum(dtype=np.int64)
        tp[b] = this_tp
        fp[b] = this_fp
        fn[b] = this_fn
        pred_masked[b] = p_m.sum(dtype=np.int64)
        gt_masked[b] = t_m.sum(dtype=np.int64)
        pred_all[b] = p.sum(dtype=np.int64)
        gt_all[b] = t.sum(dtype=np.int64)
        m = dice_iou_precision_recall(this_tp, this_fp, this_fn)
        case_rows.append({
            "bit_index": b,
            "bit_name": name,
            "stage": STAGES[b],
            "tp": int(this_tp),
            "fp": int(this_fp),
            "fn": int(this_fn),
            "pred_voxels_masked": int(pred_masked[b]),
            "gt_voxels_masked": int(gt_masked[b]),
            "pred_voxels_all_volume": int(pred_all[b]),
            "gt_voxels_all_volume": int(gt_all[b]),
            **m,
        })
    return case_rows, tp, fp, fn, pred_masked, gt_masked, pred_all, gt_all


def summarize_global(total_tp, total_fp, total_fn, total_pred_masked, total_gt_masked, total_pred_all, total_gt_all):
    rows = []
    for b, name in enumerate(BIT_NAMES):
        m = dice_iou_precision_recall(total_tp[b], total_fp[b], total_fn[b])
        rows.append({
            "bit_index": b,
            "bit_name": name,
            "stage": STAGES[b],
            "tp": int(total_tp[b]),
            "fp": int(total_fp[b]),
            "fn": int(total_fn[b]),
            "pred_voxels_masked": int(total_pred_masked[b]),
            "gt_voxels_masked": int(total_gt_masked[b]),
            "pred_voxels_all_volume": int(total_pred_all[b]),
            "gt_voxels_all_volume": int(total_gt_all[b]),
            **m,
        })
    return pd.DataFrame(rows)


def eval_sem9_like_validation(
    pred_npz_dir: Path,
    gt_npz_dir: Path,
    output_xlsx: Path,
    save_csv_dir: Path | None = None,
    threshold: float = 0.5,
    node_mask_mode: str = "foreground",
    case_ids: list[str] | None = None,
    background_label: int = 0,
    ignore_label: int = -1,
):
    node_mask_mode = node_mask_mode.lower()
    if node_mask_mode not in {"foreground", "valid"}:
        raise ValueError("node_mask_mode must be 'foreground' or 'valid'")

    pred_files = sorted(pred_npz_dir.glob("*.npz"))
    if case_ids:
        case_set = set(case_ids)
        pred_files = [p for p in pred_files if case_id_from_pred_npz(p) in case_set]
    if not pred_files:
        raise RuntimeError(f"No prediction NPZ files found in {pred_npz_dir}")

    all_case_rows = []
    total_tp = np.zeros(9, dtype=np.float64)
    total_fp = np.zeros(9, dtype=np.float64)
    total_fn = np.zeros(9, dtype=np.float64)
    total_pred_masked = np.zeros(9, dtype=np.float64)
    total_gt_masked = np.zeros(9, dtype=np.float64)
    total_pred_all = np.zeros(9, dtype=np.float64)
    total_gt_all = np.zeros(9, dtype=np.float64)
    case_status = []

    for i, pred_path in enumerate(tqdm(pred_files, desc="Eval test like perform_actual_validation"), 1):
        cid = case_id_from_pred_npz(pred_path)
        gt_path = gt_npz_dir / f"{cid}.npz"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing GT NPZ for {cid}: {gt_path}")
        pred_prob, pred_meta = load_prediction_prob(pred_path)
        gt_bits, raw, gt_meta = load_gt_npz(gt_path)
        gt_bits, raw, alignment = align_to_pred(pred_prob, gt_bits, raw)
        if raw is not None and raw.shape != pred_prob.shape[1:]:
            raise ValueError(f"{cid}: raw_label shape {raw.shape} does not match pred spatial shape {pred_prob.shape[1:]}")

        rows, tp, fp, fn, pred_m, gt_m, pred_all, gt_all = compute_case_metrics_like_validation(
            pred_prob,
            gt_bits,
            raw,
            threshold=threshold,
            node_mask_mode=node_mask_mode,
            background_label=background_label,
            ignore_label=ignore_label,
        )
        for r in rows:
            r.update({
                "case_id": cid,
                "shape": str(tuple(pred_prob.shape)),
                "alignment": alignment,
                "threshold": threshold,
                "node_mask_mode": node_mask_mode,
                "input_mode": pred_meta.get("input_mode"),
            })
            all_case_rows.append(r)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_pred_masked += pred_m
        total_gt_masked += gt_m
        total_pred_all += pred_all
        total_gt_all += gt_all
        case_status.append({
            "case_id": cid,
            "pred_path": str(pred_path),
            "gt_path": str(gt_path),
            "shape": str(tuple(pred_prob.shape)),
            "alignment": alignment,
            "input_mode": pred_meta.get("input_mode"),
        })
        print(f"[{i}/{len(pred_files)}] {cid}: pred={pred_prob.shape}, gt={gt_bits.shape}, alignment={alignment}, mode={pred_meta.get('input_mode')}")

    df_case = pd.DataFrame(all_case_rows)
    df_summary = summarize_global(total_tp, total_fp, total_fn, total_pred_masked, total_gt_masked, total_pred_all, total_gt_all)
    df_stage = df_summary.groupby("stage", dropna=False).agg(
        n_bits=("bit_name", "count"),
        mean_dice=("dice", "mean"),
        mean_iou=("iou", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum"),
        pred_voxels_masked=("pred_voxels_masked", "sum"),
        gt_voxels_masked=("gt_voxels_masked", "sum"),
        pred_voxels_all_volume=("pred_voxels_all_volume", "sum"),
        gt_voxels_all_volume=("gt_voxels_all_volume", "sum"),
    ).reset_index()

    # Validation-like JSON summary, same style as perform_actual_validation.
    summary_json = {
        "validation_type": "hbc_sem9_binary_maps_only_test_like_perform_actual_validation",
        "note": "No semantic-class decoding was performed. Bits 1-8 are evaluated under GT foreground mask by default, matching perform_actual_validation.",
        "node_mask_mode": node_mask_mode,
        "threshold": threshold,
        "bit_names": BIT_NAMES,
        "dice": {row.bit_name: float(row.dice) for row in df_summary.itertuples()},
        "iou": {row.bit_name: float(row.iou) for row in df_summary.itertuples()},
        "tp": {row.bit_name: int(row.tp) for row in df_summary.itertuples()},
        "fp": {row.bit_name: int(row.fp) for row in df_summary.itertuples()},
        "fn": {row.bit_name: int(row.fn) for row in df_summary.itertuples()},
        "case_status": case_status,
    }

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        df_case.to_excel(writer, sheet_name="per_case_bit_metrics", index=False)
        df_summary.to_excel(writer, sheet_name="summary_binary_like_val", index=False)
        df_stage.to_excel(writer, sheet_name="summary_stage_like_val", index=False)
        pd.DataFrame(case_status).to_excel(writer, sheet_name="case_status", index=False)
        pd.DataFrame([{"key": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v} for k, v in summary_json.items()]).to_excel(writer, sheet_name="summary_json_like", index=False)

    json_path = output_xlsx.with_suffix(".summary_binary_like_validation.json")
    json_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    if save_csv_dir is not None:
        save_csv_dir.mkdir(parents=True, exist_ok=True)
        df_case.to_csv(save_csv_dir / "per_case_bit_metrics.csv", index=False)
        df_summary.to_csv(save_csv_dir / "summary_binary_like_val.csv", index=False)
        df_stage.to_csv(save_csv_dir / "summary_stage_like_val.csv", index=False)
        pd.DataFrame(case_status).to_csv(save_csv_dir / "case_status.csv", index=False)

    print(f"Excel saved to: {output_xlsx}")
    print(f"JSON saved to:  {json_path}")
    print("HBC-Sem9 test binary Dice like perform_actual_validation: " + ", ".join([f"{r.bit_name}={r.dice:.4f}" for r in df_summary.itertuples()]))
    return summary_json


def split_case_ids(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    return [v.strip() for v in value.replace(",", " ").split() if v.strip()]


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("convert", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pc.add_argument("--labels_dir", required=True, type=Path)
    pc.add_argument("--codebook_json", required=True, type=Path)
    pc.add_argument("--output_dir", required=True, type=Path)
    pc.add_argument("--axis_order", choices=["zyx", "xyz"], default="zyx", help="Use zyx for nnU-Net-style arrays from nibabel labels.")
    pc.add_argument("--case_ids", default=None)
    pc.add_argument("--overwrite", action="store_true")

    pe = sub.add_parser("eval", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pe.add_argument("--pred_npz_dir", required=True, type=Path)
    pe.add_argument("--gt_npz_dir", required=True, type=Path)
    pe.add_argument("--output_xlsx", required=True, type=Path)
    pe.add_argument("--save_csv_dir", type=Path, default=None)
    pe.add_argument("--threshold", type=float, default=0.5)
    pe.add_argument("--node_mask_mode", choices=["foreground", "valid"], default="foreground")
    pe.add_argument("--background_label", type=int, default=0)
    pe.add_argument("--ignore_label", type=int, default=-1)
    pe.add_argument("--case_ids", default=None)

    pb = sub.add_parser("both", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pb.add_argument("--labels_dir", required=True, type=Path)
    pb.add_argument("--codebook_json", required=True, type=Path)
    pb.add_argument("--gt_npz_dir", required=True, type=Path)
    pb.add_argument("--pred_npz_dir", required=True, type=Path)
    pb.add_argument("--output_xlsx", required=True, type=Path)
    pb.add_argument("--save_csv_dir", type=Path, default=None)
    pb.add_argument("--axis_order", choices=["zyx", "xyz"], default="zyx")
    pb.add_argument("--threshold", type=float, default=0.5)
    pb.add_argument("--node_mask_mode", choices=["foreground", "valid"], default="foreground")
    pb.add_argument("--background_label", type=int, default=0)
    pb.add_argument("--ignore_label", type=int, default=-1)
    pb.add_argument("--case_ids", default=None)
    pb.add_argument("--overwrite", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    case_ids = split_case_ids(getattr(args, "case_ids", None))
    if args.command == "convert":
        convert_labels_to_gt_npz(args.labels_dir, args.output_dir, args.codebook_json, args.axis_order, case_ids, args.overwrite)
    elif args.command == "eval":
        eval_sem9_like_validation(
            args.pred_npz_dir,
            args.gt_npz_dir,
            args.output_xlsx,
            args.save_csv_dir,
            args.threshold,
            args.node_mask_mode,
            case_ids,
            args.background_label,
            args.ignore_label,
        )
    elif args.command == "both":
        convert_labels_to_gt_npz(args.labels_dir, args.gt_npz_dir, args.codebook_json, args.axis_order, case_ids, args.overwrite)
        eval_sem9_like_validation(
            args.pred_npz_dir,
            args.gt_npz_dir,
            args.output_xlsx,
            args.save_csv_dir,
            args.threshold,
            args.node_mask_mode,
            case_ids,
            args.background_label,
            args.ignore_label,
        )
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
