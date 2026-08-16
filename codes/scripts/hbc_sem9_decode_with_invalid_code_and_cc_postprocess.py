#!/usr/bin/env python
"""Decode HBC-Sem9 binary predictions to class labels, then optionally apply CC post-processing.

This script is intended to replace a CC-only postprocess script when you want the
inference pipeline to explicitly handle voxel-wise 9-bit HBC codes.

python hbc_sem9_decode_with_invalid_code_and_cc_postprocess.py \
  --binary_npz_dir /path/to/binary_npz \
  --codebook_json /code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json \
  --metrics_csv /path/to/metrics.csv \
  --output_dir /path/to/decoded_output \
  --threshold 0.5 \
  --invalid_strategy nearest \
  --cc_postprocess \
  --save_nii \
  --num_workers 8

Main steps
----------
1. Read per-case NPZ files containing 9 binary probability maps or logits.
2. Threshold them into 9-bit codes in the order:
      [root, group_b0, group_b1, group_b2, group_b3, leaf_b0, leaf_b1, leaf_b2, leaf_b3]
3. Decode valid codes with a Hierarchical Binary Codebook.
4. Handle invalid codes:
      - root bit == 0  -> background
      - root bit == 1  -> nearest valid foreground code by Hamming distance, or background
5. Optionally apply conservative connected-component filtering on the decoded label map.

The script is deliberately flexible about NPZ and JSON formats because different
training/inference versions may save slightly different key names.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import nibabel as nib
from tqdm import tqdm


BIT_NAMES = [
    "root",
    "group_b0", "group_b1", "group_b2", "group_b3",
    "leaf_b0", "leaf_b1", "leaf_b2", "leaf_b3",
]
NUM_BITS = 9
NUM_CODES = 1 << NUM_BITS


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return 1.0 / (1.0 + np.exp(-x))


def parse_thresholds(threshold: float, thresholds: str | None) -> np.ndarray:
    if thresholds is None or thresholds.strip() == "":
        return np.full((NUM_BITS,), float(threshold), dtype=np.float32)
    vals = [float(v.strip()) for v in thresholds.split(",") if v.strip() != ""]
    if len(vals) != NUM_BITS:
        raise ValueError(f"--thresholds must contain {NUM_BITS} comma-separated values, got {len(vals)}")
    return np.asarray(vals, dtype=np.float32)


def normalize_bit_array(arr: np.ndarray, key: str) -> np.ndarray:
    """Return array with shape [9, D, H, W].

    Accepted shapes:
      [9, D, H, W]
      [D, H, W, 9]
      [1, 9, D, H, W]
      [1, D, H, W, 9]
    """
    a = np.asarray(arr)
    if a.ndim == 5 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 4:
        raise ValueError(f"{key!r} must be 4D or batch-1 5D, got shape {a.shape}")
    if a.shape[0] == NUM_BITS:
        return a.astype(np.float32, copy=False)
    if a.shape[-1] == NUM_BITS:
        return np.moveaxis(a, -1, 0).astype(np.float32, copy=False)
    raise ValueError(f"{key!r} must have 9 channels on first or last axis, got shape {a.shape}")


def get_npz_first(arr: np.lib.npyio.NpzFile, keys: Iterable[str]) -> tuple[str, np.ndarray] | None:
    for k in keys:
        if k in arr:
            return k, arr[k]
    return None


def load_binary_prediction_from_npz(npz_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load 9-channel probability maps from an NPZ file.

    Supported input styles:
    1. Combined 9-channel probabilities:
       sem9_prob, sem9_probs, pred_prob, pred_probs, probabilities, probs
    2. Combined 9-channel logits:
       sem9_logits, pred_logits, logits, binary_logits
    3. Separate branch probabilities/logits:
       root_prob + group_prob + leaf_prob
       root_logits + group_logits + leaf_logits
       root_logits + group_logits + inner_logits
    """
    arr = np.load(npz_path)
    meta: dict[str, Any] = {"source_file": str(npz_path), "input_mode": None}

    prob_keys = ("sem9_prob", "sem9_probs", "pred_prob", "pred_probs", "probabilities", "probs", "binary_prob", "binary_probs")
    logit_keys = ("sem9_logits", "pred_logits", "logits", "binary_logits")

    hit = get_npz_first(arr, prob_keys)
    if hit is not None:
        key, value = hit
        meta["input_mode"] = f"combined_prob:{key}"
        prob = normalize_bit_array(value, key)
        return prob, meta

    hit = get_npz_first(arr, logit_keys)
    if hit is not None:
        key, value = hit
        meta["input_mode"] = f"combined_logits:{key}"
        logits = normalize_bit_array(value, key)
        return sigmoid(logits), meta

    # Separate probabilities.
    if "root_prob" in arr and "group_prob" in arr and ("leaf_prob" in arr or "inner_prob" in arr):
        leaf_key = "leaf_prob" if "leaf_prob" in arr else "inner_prob"
        root = normalize_branch(arr["root_prob"], 1, "root_prob")
        group = normalize_branch(arr["group_prob"], 4, "group_prob")
        leaf = normalize_branch(arr[leaf_key], 4, leaf_key)
        meta["input_mode"] = f"separate_prob:root_prob,group_prob,{leaf_key}"
        return np.concatenate([root, group, leaf], axis=0).astype(np.float32, copy=False), meta

    # Separate logits.
    if "root_logits" in arr and "group_logits" in arr and ("leaf_logits" in arr or "inner_logits" in arr):
        leaf_key = "leaf_logits" if "leaf_logits" in arr else "inner_logits"
        root = sigmoid(normalize_branch(arr["root_logits"], 1, "root_logits"))
        group = sigmoid(normalize_branch(arr["group_logits"], 4, "group_logits"))
        leaf = sigmoid(normalize_branch(arr[leaf_key], 4, leaf_key))
        meta["input_mode"] = f"separate_logits:root_logits,group_logits,{leaf_key}"
        return np.concatenate([root, group, leaf], axis=0).astype(np.float32, copy=False), meta

    raise KeyError(
        f"{npz_path.name} does not contain supported HBC binary outputs. "
        "Expected a combined 9-channel prob/logit key, or separate root/group/leaf prob/logit keys. "
        f"Available keys: {list(arr.keys())}"
    )


def normalize_branch(arr: np.ndarray, channels: int, key: str) -> np.ndarray:
    """Return branch array with shape [channels, D, H, W]."""
    a = np.asarray(arr)
    if a.ndim == 5 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 4:
        raise ValueError(f"{key!r} must be 4D or batch-1 5D, got shape {a.shape}")
    if a.shape[0] == channels:
        return a.astype(np.float32, copy=False)
    if a.shape[-1] == channels:
        return np.moveaxis(a, -1, 0).astype(np.float32, copy=False)
    raise ValueError(f"{key!r} must have {channels} channels on first or last axis, got shape {a.shape}")


def load_raw_label_if_present(npz_path: Path) -> np.ndarray | None:
    arr = np.load(npz_path)
    if "raw_label" in arr:
        return arr["raw_label"].astype(np.int16, copy=False)
    if "gt" in arr:
        return arr["gt"].astype(np.int16, copy=False)
    if "label" in arr:
        return arr["label"].astype(np.int16, copy=False)
    return None


def case_id_from_path(p: Path) -> str:
    stem = p.stem
    for suffix in ("_binary", "_sem9", "_pred9", "_pred77", "_pred", "_npz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


# -----------------------------------------------------------------------------
# Codebook parsing and invalid-code handling
# -----------------------------------------------------------------------------

def bits_to_tuple(code: Any) -> tuple[int, ...]:
    """Convert code in many common formats to a 9-int tuple."""
    if isinstance(code, str):
        s = code.strip().replace(" ", "").replace("_", "").replace("-", "")
        if s.startswith("0b"):
            s = s[2:]
        if len(s) != NUM_BITS or any(ch not in "01" for ch in s):
            raise ValueError(f"Invalid code string {code!r}; expected 9 binary characters")
        return tuple(int(ch) for ch in s)
    if isinstance(code, (list, tuple, np.ndarray)):
        vals = [int(v) for v in list(code)]
        if len(vals) != NUM_BITS or any(v not in (0, 1) for v in vals):
            raise ValueError(f"Invalid code list {code!r}; expected {NUM_BITS} values in {{0,1}}")
        return tuple(vals)
    raise TypeError(f"Unsupported code type: {type(code)}")


def code_tuple_to_int(bits: tuple[int, ...]) -> int:
    """MSB order: root is bit 8, final leaf bit is bit 0."""
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return int(out)


def code_int_to_bits(code_int: int) -> tuple[int, ...]:
    return tuple((code_int >> shift) & 1 for shift in range(NUM_BITS - 1, -1, -1))


def extract_label_and_code_from_record(record: dict[str, Any]) -> tuple[int | None, tuple[int, ...] | None, str | None]:
    label_keys = ("label", "id", "class", "class_id", "raw_label", "target", "value")
    code_keys = ("code", "bits", "binary_code", "semantic_code", "hbc_code", "sem9", "bit_code")
    name_keys = ("name", "class_name", "label_name")

    label = None
    for k in label_keys:
        if k in record:
            try:
                label = int(record[k])
                break
            except Exception:
                pass

    code = None
    for k in code_keys:
        if k in record:
            code = bits_to_tuple(record[k])
            break

    name = None
    for k in name_keys:
        if k in record and record[k] is not None:
            name = str(record[k])
            break

    return label, code, name


def load_codebook(codebook_json: str | Path) -> tuple[dict[int, int], dict[int, tuple[int, ...]], dict[int, str]]:
    """Return (code_int_to_label, label_to_code_tuple, label_to_name).

    Tries to support common JSON layouts:
      {"classes": [{"label": 1, "code": [1,0,...], "name": "..."}, ...]}
      {"codebook": {"1": [1,0,...], "2": "100010001"}}
      {"1": {"code": [1,0,...], "name": "..."}, "2": ...}
      {"100010001": 14, "100010010": 15}
    """
    p = Path(codebook_json)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records: list[tuple[int, tuple[int, ...], str | None]] = []

    def add_record(label: int | None, code: tuple[int, ...] | None, name: str | None = None):
        if label is None or code is None:
            return
        records.append((int(label), code, name))

    if isinstance(data, list):
        for rec in data:
            if isinstance(rec, dict):
                label, code, name = extract_label_and_code_from_record(rec)
                add_record(label, code, name)

    elif isinstance(data, dict):
        # list containers
        for container_key in ("classes", "labels", "items", "structures", "nodes"):
            if container_key in data and isinstance(data[container_key], list):
                for rec in data[container_key]:
                    if isinstance(rec, dict):
                        label, code, name = extract_label_and_code_from_record(rec)
                        add_record(label, code, name)

        # dict containers
        for container_key in ("codebook", "label_to_code", "labels_to_code", "mapping"):
            if container_key in data and isinstance(data[container_key], dict):
                parse_mapping_dict(data[container_key], records)

        # If no records yet, try the root dict itself.
        if not records:
            parse_mapping_dict(data, records)

    if not records:
        raise ValueError(
            f"Could not parse any label-code pairs from {codebook_json}. "
            "Please provide JSON with labels and 9-bit codes."
        )

    code_to_label: dict[int, int] = {}
    label_to_code: dict[int, tuple[int, ...]] = {}
    label_to_name: dict[int, str] = {}

    for label, code, name in records:
        code_int = code_tuple_to_int(code)
        if code_int in code_to_label and code_to_label[code_int] != label:
            raise ValueError(f"Duplicate code {code} assigned to labels {code_to_label[code_int]} and {label}")
        code_to_label[code_int] = label
        label_to_code[label] = code
        if name is not None:
            label_to_name[label] = name

    # Always make all-zero code background unless explicitly assigned otherwise.
    bg_code = 0
    if bg_code not in code_to_label:
        code_to_label[bg_code] = 0
        label_to_code.setdefault(0, tuple([0] * NUM_BITS))
        label_to_name.setdefault(0, "background")

    return code_to_label, label_to_code, label_to_name


def parse_mapping_dict(d: dict[str, Any], records: list[tuple[int, tuple[int, ...], str | None]]):
    for k, v in d.items():
        # Case A: key is label, value is code or record.
        try:
            key_as_label = int(k)
        except Exception:
            key_as_label = None

        if key_as_label is not None:
            if isinstance(v, dict):
                label, code, name = extract_label_and_code_from_record(v)
                if label is None:
                    label = key_as_label
                if code is None:
                    # Sometimes nested dict may store the code under a single obvious key.
                    continue
                records.append((int(label), code, name))
            else:
                try:
                    records.append((int(key_as_label), bits_to_tuple(v), None))
                except Exception:
                    pass
            continue

        # Case B: key is code string, value is label or record.
        try:
            key_as_code = bits_to_tuple(k)
        except Exception:
            key_as_code = None

        if key_as_code is not None:
            if isinstance(v, dict):
                label, _, name = extract_label_and_code_from_record(v)
                if label is not None:
                    records.append((int(label), key_as_code, name))
            else:
                try:
                    records.append((int(v), key_as_code, None))
                except Exception:
                    pass


def make_decode_tables(
    code_to_label: dict[int, int],
    invalid_strategy: str = "nearest",
    prefer_same_group: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create a 512-entry lookup table from predicted code_int to output label."""
    exact = np.full((NUM_CODES,), -1, dtype=np.int16)
    for code_int, label in code_to_label.items():
        if 0 <= code_int < NUM_CODES:
            exact[code_int] = int(label)

    valid_fg_codes = sorted([c for c, lab in code_to_label.items() if int(lab) > 0])
    if not valid_fg_codes:
        raise ValueError("Codebook must contain at least one foreground label with label > 0")

    final = np.full((NUM_CODES,), 0, dtype=np.int16)
    correction = np.empty((NUM_CODES,), dtype=object)

    for c in range(NUM_CODES):
        if exact[c] >= 0:
            final[c] = exact[c]
            correction[c] = "exact"
            continue

        bits = code_int_to_bits(c)
        root_bit = bits[0]
        if root_bit == 0:
            final[c] = 0
            correction[c] = "invalid_root0_to_background"
            continue

        if invalid_strategy == "background":
            final[c] = 0
            correction[c] = "invalid_root1_to_background"
            continue

        candidates = valid_fg_codes
        if prefer_same_group:
            group = bits[1:5]
            same_group = [vc for vc in valid_fg_codes if code_int_to_bits(vc)[1:5] == group]
            if same_group:
                candidates = same_group

        best_code = min(
            candidates,
            key=lambda vc: (hamming_bits(bits, code_int_to_bits(vc)), int(code_to_label[vc])),
        )
        final[c] = int(code_to_label[best_code])
        correction[c] = "invalid_root1_to_nearest_valid_foreground"

    report = {
        "num_valid_codes_in_codebook": int(np.sum(exact >= 0)),
        "num_valid_foreground_codes": int(len(valid_fg_codes)),
        "invalid_strategy": invalid_strategy,
        "prefer_same_group": bool(prefer_same_group),
    }
    return final, report


def hamming_bits(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return int(sum(int(x) != int(y) for x, y in zip(a, b)))


def prob_to_bits_and_code_int(prob: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if prob.shape[0] != NUM_BITS:
        raise ValueError(f"Expected prob shape [9,D,H,W], got {prob.shape}")
    bits = (prob >= thresholds[:, None, None, None]).astype(np.uint8)
    code_int = np.zeros(prob.shape[1:], dtype=np.uint16)
    for i in range(NUM_BITS):
        code_int = (code_int << 1) | bits[i].astype(np.uint16)
    return bits, code_int


def decode_codes(code_int: np.ndarray, decode_table: np.ndarray, code_to_label: dict[int, int]) -> tuple[np.ndarray, dict[str, int]]:
    exact_lookup = np.full((NUM_CODES,), -1, dtype=np.int16)
    for c, lab in code_to_label.items():
        exact_lookup[c] = int(lab)

    exact_label = exact_lookup[code_int]
    invalid = exact_label < 0
    root0_invalid = invalid & (code_int < 256)  # MSB/root bit is 0.
    root1_invalid = invalid & (code_int >= 256)

    pred = decode_table[code_int].astype(np.int16, copy=False)

    report = {
        "num_voxels": int(code_int.size),
        "num_exact_code_voxels": int((~invalid).sum()),
        "num_invalid_code_voxels": int(invalid.sum()),
        "num_invalid_root0_voxels": int(root0_invalid.sum()),
        "num_invalid_root1_voxels": int(root1_invalid.sum()),
        "num_output_background_voxels": int((pred == 0).sum()),
    }
    return pred, report


# -----------------------------------------------------------------------------
# Optional connected-component filtering, adapted from the user's CC-only script
# -----------------------------------------------------------------------------

def category(label: int, name: str) -> str:
    name_l = name.lower()

    if label in {1, 2, 5, 6, 7}:
        return "large"
    if label in {3, 4}:
        return "major_canal"
    if label in {43, 44, 45}:
        return "tiny_canal"
    if 11 <= label <= 42:
        return "tooth"
    if 46 <= label <= 77:
        return "pulp"
    if label in {8, 9, 10}:
        return "material"

    if "pulp" in name_l:
        return "pulp"
    if "tooth" in name_l:
        return "tooth"
    if "canal" in name_l:
        return "tiny_canal"

    return "other"


def load_label_names_from_csv(metrics_csv: str | Path | None) -> dict[int, str]:
    names = {}
    if metrics_csv is None:
        return names
    p = Path(metrics_csv)
    if not p.exists():
        return names
    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if "label" in r:
                names[int(r["label"])] = r.get("name", f"label_{r['label']}")
    return names


def get_threshold(label: int, name: str, comp_sizes: np.ndarray, pred_voxels: int) -> int:
    """Adaptive class-wise connected-component threshold.

    This threshold is intentionally conservative. It removes only tiny islands.
    It does not try to reshape predictions aggressively.
    """
    if len(comp_sizes) == 0:
        return 0

    largest = int(comp_sizes.max())
    cat = category(label, name)

    if cat == "large":
        return int(max(100, min(3000, 0.001 * largest)))
    if cat == "major_canal":
        return int(max(5, min(80, 0.003 * largest)))
    if cat == "tiny_canal":
        return 30
    if cat == "tooth":
        return int(max(20, min(300, 0.01 * largest)))
    if cat == "pulp":
        return int(max(3, min(30, 0.01 * largest)))
    if cat == "material":
        return int(max(20, min(300, 0.005 * largest)))
    return int(max(10, min(200, 0.005 * largest)))


def filter_one_label(mask: np.ndarray, label: int, name: str, connectivity: int = 26) -> tuple[np.ndarray, dict[str, int]]:
    try:
        from scipy import ndimage as ndi
    except Exception as e:
        raise RuntimeError("scipy is required for --cc_postprocess") from e

    if connectivity == 6:
        structure = ndi.generate_binary_structure(3, 1)
    elif connectivity == 18:
        structure = ndi.generate_binary_structure(3, 2)
    elif connectivity == 26:
        structure = np.ones((3, 3, 3), dtype=bool)
    else:
        raise ValueError("connectivity must be 6, 18, or 26")

    cc, n = ndi.label(mask, structure=structure)
    if n == 0:
        return mask, {"components": 0, "kept_components": 0, "removed_components": 0, "removed_voxels": 0, "threshold": 0}

    sizes = np.bincount(cc.ravel())[1:]
    pred_voxels = int(mask.sum())
    thr = get_threshold(label, name, sizes, pred_voxels)
    keep = sizes >= thr

    # Safety: never erase a class completely if it existed.
    if not np.any(keep):
        keep[np.argmax(sizes)] = True

    keep_ids = np.where(keep)[0] + 1
    keep_mask = np.isin(cc, keep_ids)
    removed = mask & (~keep_mask)

    return keep_mask, {
        "components": int(n),
        "kept_components": int(len(keep_ids)),
        "removed_components": int(n - len(keep_ids)),
        "removed_voxels": int(removed.sum()),
        "threshold": int(thr),
    }


def apply_cc_filter(pred: np.ndarray, label_names: dict[int, str], connectivity: int = 26) -> tuple[np.ndarray, list[dict[str, Any]]]:
    labels = sorted([int(x) for x in np.unique(pred) if int(x) > 0])
    out = pred.copy()
    cc_rows: list[dict[str, Any]] = []

    for lab in labels:
        name = label_names.get(lab, f"label_{lab}")
        mask = pred == lab
        if not np.any(mask):
            continue
        keep_mask, report = filter_one_label(mask, lab, name, connectivity=connectivity)
        out[mask] = 0
        out[keep_mask] = lab
        row = {"label": lab, "name": name}
        row.update(report)
        cc_rows.append(row)

    return out.astype(np.int16, copy=False), cc_rows


# -----------------------------------------------------------------------------
# Metrics and IO
# -----------------------------------------------------------------------------

def compute_metrics(pred: np.ndarray, gt: np.ndarray, labels: list[int], label_names: dict[int, str]) -> list[dict[str, Any]]:
    max_label = int(max(max(labels), pred.max(), gt.max())) if labels else int(max(pred.max(), gt.max()))
    valid = gt >= 0
    p = np.clip(pred[valid].astype(np.int64), 0, max_label)
    g = np.clip(gt[valid].astype(np.int64), 0, max_label)

    n = max_label + 1
    conf = np.bincount(g * n + p, minlength=n * n).reshape(n, n)

    rows = []
    for lab in labels:
        if lab == 0:
            continue
        tp = int(conf[lab, lab])
        fp = int(conf[:, lab].sum() - tp)
        fn = int(conf[lab, :].sum() - tp)
        dden = 2 * tp + fp + fn
        iden = tp + fp + fn
        rows.append({
            "label": lab,
            "name": label_names.get(lab, f"label_{lab}"),
            "dice": float(2 * tp / dden) if dden > 0 else float("nan"),
            "iou": float(tp / iden) if iden > 0 else float("nan"),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_voxels": int(conf[:, lab].sum()),
            "gt_voxels": int(conf[lab, :].sum()),
        })
    return rows


def summarize(per_case_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = sorted(set(int(r["label"]) for r in per_case_rows))
    out = []
    for lab in labels:
        rows = [r for r in per_case_rows if int(r["label"]) == lab]
        name = rows[0]["name"]
        tp = sum(int(r["tp"]) for r in rows)
        fp = sum(int(r["fp"]) for r in rows)
        fn = sum(int(r["fn"]) for r in rows)
        pred_voxels = sum(int(r["pred_voxels"]) for r in rows)
        gt_voxels = sum(int(r["gt_voxels"]) for r in rows)
        dden = 2 * tp + fp + fn
        iden = tp + fp + fn
        out.append({
            "label": lab,
            "name": name,
            "dice": float(2 * tp / dden) if dden > 0 else float("nan"),
            "iou": float(tp / iden) if iden > 0 else float("nan"),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_voxels": pred_voxels,
            "gt_voxels": gt_voxels,
        })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_nifti(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(arr.astype(np.int16, copy=False), np.eye(4))
    nib.save(img, str(path))


# -----------------------------------------------------------------------------
# Per-case processing
# -----------------------------------------------------------------------------

def process_one(
    npz_path_str: str,
    output_dir_str: str,
    thresholds_list: list[float],
    code_to_label_items: list[tuple[int, int]],
    decode_table_list: list[int],
    label_names: dict[int, str],
    cc_postprocess: bool,
    connectivity: int,
    save_nii: bool,
    save_bits: bool,
    save_invalid_mask: bool,
) -> dict[str, Any]:
    npz_path = Path(npz_path_str)
    output_dir = Path(output_dir_str)
    thresholds = np.asarray(thresholds_list, dtype=np.float32)
    code_to_label = {int(k): int(v) for k, v in code_to_label_items}
    decode_table = np.asarray(decode_table_list, dtype=np.int16)

    case_id = case_id_from_path(npz_path)

    prob, meta = load_binary_prediction_from_npz(npz_path)
    bits, code_int = prob_to_bits_and_code_int(prob, thresholds)
    pred_raw, decode_report = decode_codes(code_int, decode_table, code_to_label)

    pred_out = pred_raw
    cc_rows: list[dict[str, Any]] = []
    if cc_postprocess:
        pred_out, cc_rows = apply_cc_filter(pred_raw, label_names, connectivity=connectivity)
        for r in cc_rows:
            r["case_id"] = case_id

    gt = load_raw_label_if_present(npz_path)
    labels = sorted(set(int(x) for x in np.unique(pred_out) if int(x) >= 0))
    if gt is not None:
        labels = sorted(set(labels) | set(int(x) for x in np.unique(gt) if int(x) >= 0))

    metric_rows: list[dict[str, Any]] = []
    if gt is not None:
        metric_rows = compute_metrics(pred_out, gt, labels, label_names)
        for r in metric_rows:
            r["case_id"] = case_id

    out_npz = output_dir / "npz_decoded" / f"{case_id}_decoded.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "pred_label_raw_decode": pred_raw.astype(np.int16, copy=False),
        "pred_label": pred_out.astype(np.int16, copy=False),
        "code_int": code_int.astype(np.uint16, copy=False),
    }
    if save_bits:
        payload["pred_bits"] = bits.astype(np.uint8, copy=False)
    if save_invalid_mask:
        exact_lookup = np.full((NUM_CODES,), -1, dtype=np.int16)
        for c, lab in code_to_label.items():
            exact_lookup[c] = int(lab)
        payload["invalid_code_mask"] = (exact_lookup[code_int] < 0)
    if gt is not None:
        payload["raw_label"] = gt.astype(np.int16, copy=False)
    np.savez_compressed(out_npz, **payload)

    if save_nii:
        nii_dir = output_dir / ("nii_postprocessed" if cc_postprocess else "nii_decoded")
        write_nifti(pred_out, nii_dir / f"{case_id}_decoded.nii.gz")

    decode_row = {
        "case_id": case_id,
        "input_mode": meta.get("input_mode", "unknown"),
        "output_npz": str(out_npz),
    }
    decode_row.update(decode_report)
    decode_row["invalid_code_rate"] = float(decode_report["num_invalid_code_voxels"] / max(1, decode_report["num_voxels"]))
    decode_row["invalid_root1_rate"] = float(decode_report["num_invalid_root1_voxels"] / max(1, decode_report["num_voxels"]))

    return {
        "case_id": case_id,
        "decode_row": decode_row,
        "cc_rows": cc_rows,
        "metric_rows": metric_rows,
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Decode HBC-Sem9 binary maps with invalid-code handling and optional CC post-processing."
    )
    ap.add_argument("--binary_npz_dir", required=True, help="Directory containing NPZ files with 9 binary probs/logits")
    ap.add_argument("--codebook_json", required=True, help="Hierarchical Binary Codebook JSON")
    ap.add_argument("--metrics_csv", default=None, help="Optional CSV used only to read label names")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.5, help="Default threshold for all 9 bits")
    ap.add_argument("--thresholds", default=None, help="Optional 9 comma-separated thresholds")
    ap.add_argument("--invalid_strategy", choices=["nearest", "background"], default="nearest")
    ap.add_argument("--no_prefer_same_group", action="store_true", help="Do not prefer same group bits for nearest valid code")
    ap.add_argument("--cc_postprocess", action="store_true", help="Apply conservative connected-component filtering after decode")
    ap.add_argument("--connectivity", type=int, default=26, choices=[6, 18, 26])
    ap.add_argument("--save_nii", action="store_true")
    ap.add_argument("--save_bits", action="store_true")
    ap.add_argument("--save_invalid_mask", action="store_true")
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    pred_dir = Path(args.binary_npz_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(pred_dir.glob("*.npz"))
    if not files:
        raise RuntimeError(f"No NPZ files found in {pred_dir}")

    thresholds = parse_thresholds(args.threshold, args.thresholds)
    code_to_label, label_to_code, codebook_names = load_codebook(args.codebook_json)
    label_names = load_label_names_from_csv(args.metrics_csv)
    label_names.update({k: v for k, v in codebook_names.items() if k not in label_names})

    decode_table, table_report = make_decode_tables(
        code_to_label,
        invalid_strategy=args.invalid_strategy,
        prefer_same_group=not args.no_prefer_same_group,
    )

    print(f"binary_npz_dir: {pred_dir}")
    print(f"output_dir: {out_dir}")
    print(f"num cases: {len(files)}")
    print("mode: HBC-Sem9 binary decode + invalid-code handling" + (" + CC postprocess" if args.cc_postprocess else ""))
    print(f"thresholds: {thresholds.tolist()}")
    print(f"decode table: {table_report}")

    # Save a small decode config for reproducibility.
    with (out_dir / "decode_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": "hbc_sem9_decode_with_invalid_code_handling",
                "bit_order": BIT_NAMES,
                "thresholds": thresholds.tolist(),
                "invalid_strategy": args.invalid_strategy,
                "prefer_same_group": not args.no_prefer_same_group,
                "cc_postprocess": bool(args.cc_postprocess),
                "connectivity": int(args.connectivity),
                "codebook_json": str(args.codebook_json),
                **table_report,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    all_decode: list[dict[str, Any]] = []
    all_cc: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []

    worker_count = max(1, int(args.num_workers))
    if worker_count == 1:
        iterator = (
            process_one(
                str(p), str(out_dir), thresholds.tolist(), list(code_to_label.items()), decode_table.astype(int).tolist(),
                label_names, args.cc_postprocess, args.connectivity, args.save_nii, args.save_bits, args.save_invalid_mask,
            )
            for p in files
        )
        for r in tqdm(iterator, total=len(files), desc="Decode HBC-Sem9"):
            all_decode.append(r["decode_row"])
            all_cc.extend(r["cc_rows"])
            all_metrics.extend(r["metric_rows"])
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as ex:
            futures = [
                ex.submit(
                    process_one,
                    str(p), str(out_dir), thresholds.tolist(), list(code_to_label.items()), decode_table.astype(int).tolist(),
                    label_names, args.cc_postprocess, args.connectivity, args.save_nii, args.save_bits, args.save_invalid_mask,
                )
                for p in files
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Decode HBC-Sem9"):
                r = fut.result()
                all_decode.append(r["decode_row"])
                all_cc.extend(r["cc_rows"])
                all_metrics.extend(r["metric_rows"])

    write_csv(out_dir / "decode_invalid_code_report.csv", sorted(all_decode, key=lambda r: r["case_id"]))
    write_csv(out_dir / "connected_component_filter_report.csv", all_cc)
    write_csv(out_dir / "per_case_class_metrics.csv", all_metrics)

    summary_rows = summarize(all_metrics) if all_metrics else []
    write_csv(out_dir / "summary_class_metrics.csv", summary_rows)

    dice_vals = [float(r["dice"]) for r in summary_rows if not np.isnan(float(r["dice"]))]
    mean_dice = float(np.mean(dice_vals)) if dice_vals else float("nan")
    invalid_rates = [float(r["invalid_code_rate"]) for r in all_decode]
    invalid_root1_rates = [float(r["invalid_root1_rate"]) for r in all_decode]

    summary = {
        "mode": "hbc_sem9_decode_with_invalid_code_handling",
        "num_cases": len(files),
        "mean_dice_excluding_background": mean_dice,
        "mean_invalid_code_rate": float(np.mean(invalid_rates)) if invalid_rates else float("nan"),
        "mean_invalid_root1_rate": float(np.mean(invalid_root1_rates)) if invalid_root1_rates else float("nan"),
        "decode_report_csv": str(out_dir / "decode_invalid_code_report.csv"),
        "summary_metrics_csv": str(out_dir / "summary_class_metrics.csv"),
        "per_case_metrics_csv": str(out_dir / "per_case_class_metrics.csv"),
        "cc_report_csv": str(out_dir / "connected_component_filter_report.csv"),
    }
    with (out_dir / "summary_decode.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"mean invalid code rate: {summary['mean_invalid_code_rate']:.6f}")
    print(f"mean invalid root1 rate: {summary['mean_invalid_root1_rate']:.6f}")
    if dice_vals:
        print(f"mean Dice after decode/postprocess: {mean_dice:.6f}")
    print(f"summary: {out_dir / 'summary_decode.json'}")


if __name__ == "__main__":
    main()
