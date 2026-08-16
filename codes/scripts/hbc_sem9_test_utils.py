#!/usr/bin/env python
from __future__ import annotations

"""Shared utilities for HBC-Sem9 test-time prediction, decoding, and evaluation.

The helpers intentionally do not import nnU-Net. They can be used by the decode
and evaluation scripts after nnU-Net has already produced 9-channel binary maps.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import json
import math
import re

import numpy as np

NUM_BITS = 9
NUM_CODES = 1 << NUM_BITS
BIT_NAMES = [
    "root",
    "group_b0", "group_b1", "group_b2", "group_b3",
    "leaf_b0", "leaf_b1", "leaf_b2", "leaf_b3",
]


@dataclass(frozen=True)
class LabelInfo:
    label: int
    name: str
    group: int
    inner: int
    bits: Tuple[int, ...]
    code_int: int
    category: str


def strip_nii_suffix(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def normalize_case_id(path_or_name: str | Path, strip_modality: bool = False) -> str:
    """Normalize case ids without deleting numeric parts of the actual case id.

    ``strip_modality=True`` is intended only for raw nnU-Net image filenames
    such as ``amos_0001_0000.nii.gz``. It removes exactly one final four-digit
    modality suffix and returns ``amos_0001``. For labels, predictions, and NPZ
    files the default is ``False`` so a legitimate case id such as
    ``amos_0001`` is preserved.

    The old implementation removed ``_0000`` and then continued checking
    ``_0001``/``_0002``/``_0003``. As a result, AMOS cases 0000-0003 could all
    collapse to the same shortened id. Artifact suffixes are now removed
    independently from modality handling.
    """
    p = Path(path_or_name)
    stem = strip_nii_suffix(p.name)

    artifact_suffixes = (
        "_sem9_probs",
        "_sem9_prob",
        "_sem9_bits",
        "_binary",
        "_decoded",
        "_pred",
        "_npz",
    )
    # Strip at most one test-artifact suffix. Longest names are listed first.
    for suffix in artifact_suffixes:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    if strip_modality:
        match = re.search(r"_\d{4}$", stem)
        if match is not None:
            stem = stem[: match.start()]

    return stem


def int_to_bits(value: int, width: int) -> Tuple[int, ...]:
    return tuple((int(value) >> i) & 1 for i in reversed(range(width)))


def binary_to_gray_int(value: int) -> int:
    value = int(value)
    return value ^ (value >> 1)


def gray_to_binary_int(gray: int) -> int:
    gray = int(gray)
    out = gray
    shift = out >> 1
    while shift:
        out ^= shift
        shift >>= 1
    return int(out)


def bits_to_code_int(bits: Sequence[int]) -> int:
    if len(bits) != NUM_BITS:
        raise ValueError(f"Expected {NUM_BITS} bits, got {len(bits)}")
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return int(out)


def code_int_to_bits(code_int: int) -> Tuple[int, ...]:
    return tuple((int(code_int) >> shift) & 1 for shift in range(NUM_BITS - 1, -1, -1))


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return int(sum(int(x) != int(y) for x, y in zip(a, b)))


def code_from_group_inner(label: int, group: int, inner: int, inner_encoding: str = "gray") -> Tuple[int, ...]:
    if int(label) == 0:
        return (0,) * NUM_BITS
    group_bits = int_to_bits(group, 4)
    if inner_encoding.lower() == "gray":
        inner_code = binary_to_gray_int(inner)
    elif inner_encoding.lower() == "binary":
        inner_code = int(inner)
    else:
        raise ValueError(f"Unsupported inner_encoding={inner_encoding!r}")
    inner_bits = int_to_bits(inner_code, 4)
    return (1,) + group_bits + inner_bits


def _infer_category(name: str, group: int) -> str:
    """Default manuscript-level category grouping.

    User-facing summary groups are Organs, Vertebrae, Muscles, Ribs, Vessels, and
    Overall. TotalSegmentator labels that do not clearly belong to Vertebrae,
    Muscles, Ribs, or Vessels are placed in Organs by default. This keeps every
    foreground class represented in one of the requested average groups.
    """
    n = name.lower()
    if n.startswith("vertebrae_") or n in {"sacrum", "spinal_cord"} or int(group) in {6, 7, 8}:
        return "Vertebrae"
    if n.startswith("rib_") or n in {"sternum", "costal_cartilages"} or int(group) in {9, 10}:
        return "Ribs"
    if any(tok in n for tok in ("gluteus", "autochthon", "iliopsoas")) or int(group) in {13, 14}:
        return "Muscles"
    vessel_tokens = (
        "artery", "vein", "vena", "aorta", "pulmonary_vein", "portal_vein",
        "splenic_vein", "brachiocephalic", "carotid", "subclavian", "iliac_vena",
    )
    if any(tok in n for tok in vessel_tokens):
        return "Vessels"
    return "Organs"


def load_category_override_csv(path: str | Path | None) -> Dict[int, str]:
    if path is None:
        return {}
    import csv

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Category override CSV not found: {p}")
    out: Dict[int, str] = {}
    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "label" not in reader.fieldnames or "category" not in reader.fieldnames:
            raise ValueError("Category override CSV must contain columns: label, category")
        for row in reader:
            if not row.get("label"):
                continue
            out[int(row["label"])] = str(row["category"]).strip()
    return out


def load_hbc_sem9_codebook(
    codebook_json: str | Path | None = None,
    dataset_json: str | Path | None = None,
    category_override_csv: str | Path | None = None,
) -> Tuple[Dict[int, int], Dict[int, LabelInfo], Dict[str, Any]]:
    """Load HBC-Sem9 codebook and return code->label and label metadata.

    Supported inputs:
    1. Preferred: JSON produced by HBCSemantic9CodebookTotalSeg. It contains
       label_codes[label] = {group, inner, name} and an inner_encoding key.
    2. Fallback: dataset.json. In this case we import the canonical group list
       from nnunetv2.nets.hbc_semantic9_codebook_total_seg if available.
    """
    if codebook_json is not None:
        p = Path(codebook_json)
        cfg = json.loads(p.read_text(encoding="utf-8"))
    elif dataset_json is not None:
        cfg = _build_cfg_from_dataset_json_with_builtin_groups(dataset_json)
    else:
        raise ValueError("Either codebook_json or dataset_json must be provided")

    if "label_codes" not in cfg:
        raise ValueError(
            "Expected HBCSemantic9CodebookTotalSeg JSON with a 'label_codes' field. "
            "Please generate it from hbc_semantic9_codebook_total_seg.py first."
        )

    inner_encoding = str(cfg.get("inner_encoding", "gray")).lower()
    overrides = load_category_override_csv(category_override_csv)

    code_to_label: Dict[int, int] = {}
    label_infos: Dict[int, LabelInfo] = {}
    for label_s, rec in cfg["label_codes"].items():
        label = int(label_s)
        group = int(rec.get("group", 0))
        inner = int(rec.get("inner", 0))
        name = str(rec.get("name", f"label_{label}"))
        bits = code_from_group_inner(label, group, inner, inner_encoding=inner_encoding)
        code_int = bits_to_code_int(bits)
        category = overrides.get(label, _infer_category(name, group)) if label != 0 else "Background"
        if code_int in code_to_label and code_to_label[code_int] != label:
            raise ValueError(f"Duplicate HBC code {bits} assigned to labels {code_to_label[code_int]} and {label}")
        code_to_label[code_int] = label
        label_infos[label] = LabelInfo(
            label=label,
            name=name,
            group=group,
            inner=inner,
            bits=bits,
            code_int=code_int,
            category=category,
        )

    if 0 not in label_infos:
        bits = (0,) * NUM_BITS
        label_infos[0] = LabelInfo(0, "background", 0, 0, bits, bits_to_code_int(bits), "Background")
        code_to_label[0] = 0

    meta = {
        "task_name": cfg.get("task_name", "HBCSemantic9"),
        "inner_encoding": inner_encoding,
        "num_total_bits": int(cfg.get("num_total_bits", NUM_BITS)),
        "num_labels": len(label_infos),
        "group_names": cfg.get("group_names", {}),
        "group_descriptions": cfg.get("group_descriptions", {}),
    }
    return code_to_label, label_infos, meta


def _build_cfg_from_dataset_json_with_builtin_groups(dataset_json: str | Path) -> Dict[str, Any]:
    """Small fallback mirroring HBCSemantic9CodebookTotalSeg's TotalSeg groups."""
    # Prefer the project's authoritative implementation when available.
    try:
        from nnunetv2.nets.hbc_semantic9_codebook_total_seg import build_totalseg117_semantic9_144_cfg_from_dataset_json

        return build_totalseg117_semantic9_144_cfg_from_dataset_json(dataset_json)
    except Exception:
        pass

    # Minimal embedded fallback. This is enough for Dataset401_TotalSegmentator117.
    groups = {
        0: ["spleen", "kidney_right", "kidney_left", "gallbladder", "liver", "pancreas", "adrenal_gland_right", "adrenal_gland_left", "kidney_cyst_left", "kidney_cyst_right"],
        1: ["stomach", "small_bowel", "duodenum", "colon", "urinary_bladder", "prostate", "esophagus"],
        2: ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea"],
        3: ["heart", "aorta", "pulmonary_vein", "brachiocephalic_trunk", "atrial_appendage_left", "superior_vena_cava", "inferior_vena_cava", "portal_vein_and_splenic_vein"],
        4: ["subclavian_artery_right", "subclavian_artery_left", "common_carotid_artery_right", "common_carotid_artery_left", "brachiocephalic_vein_left", "brachiocephalic_vein_right", "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right"],
        5: ["thyroid_gland", "brain", "skull"],
        6: ["vertebrae_C1", "vertebrae_C2", "vertebrae_C3", "vertebrae_C4", "vertebrae_C5", "vertebrae_C6", "vertebrae_C7", "spinal_cord"],
        7: ["vertebrae_T1", "vertebrae_T2", "vertebrae_T3", "vertebrae_T4", "vertebrae_T5", "vertebrae_T6", "vertebrae_T7", "vertebrae_T8", "vertebrae_T9", "vertebrae_T10", "vertebrae_T11", "vertebrae_T12"],
        8: ["vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4", "vertebrae_L5", "vertebrae_S1", "sacrum"],
        9: ["rib_left_1", "rib_left_2", "rib_left_3", "rib_left_4", "rib_left_5", "rib_left_6", "rib_left_7", "rib_left_8", "rib_left_9", "rib_left_10", "rib_left_11", "rib_left_12"],
        10: ["rib_right_1", "rib_right_2", "rib_right_3", "rib_right_4", "rib_right_5", "rib_right_6", "rib_right_7", "rib_right_8", "rib_right_9", "rib_right_10", "rib_right_11", "rib_right_12", "sternum", "costal_cartilages"],
        11: ["humerus_left", "humerus_right", "scapula_left", "scapula_right", "clavicula_left", "clavicula_right"],
        12: ["femur_left", "femur_right", "hip_left", "hip_right"],
        13: ["gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right", "gluteus_minimus_left", "gluteus_minimus_right"],
        14: ["autochthon_left", "autochthon_right", "iliopsoas_left", "iliopsoas_right"],
    }
    ds = json.loads(Path(dataset_json).read_text(encoding="utf-8"))
    labels_obj = ds["labels"]
    name_to_label = {str(k): int(v) for k, v in labels_obj.items() if not isinstance(v, (list, tuple))}
    label_codes: Dict[str, Dict[str, Any]] = {"0": {"group": 0, "inner": 0, "name": "background"}}
    used = {"background"}
    for gid, names in groups.items():
        for inner, name in enumerate(names):
            if name not in name_to_label:
                raise RuntimeError(f"Class {name!r} from built-in HBC groups not found in {dataset_json}")
            label_codes[str(name_to_label[name])] = {"group": gid, "inner": inner, "name": name}
            used.add(name)
    missing = sorted(set(name_to_label) - used)
    if missing:
        raise RuntimeError("Dataset labels missing from built-in HBC groups: " + ", ".join(missing))
    return {
        "task_name": "TotalSegmentator117_HBC_Semantic9_144_PaperGroups_GrayInner",
        "background_label": 0,
        "ignore_label": -1,
        "num_total_bits": 9,
        "num_node_bits": 8,
        "num_group_bits": 4,
        "num_inner_bits": 4,
        "inner_encoding": "gray",
        "label_codes": label_codes,
    }


def make_decode_table(
    code_to_label: Mapping[int, int],
    invalid_strategy: str = "nearest",
    prefer_same_group: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Create a 512-entry predicted-code -> output-label table."""
    if invalid_strategy not in {"nearest", "background"}:
        raise ValueError("invalid_strategy must be 'nearest' or 'background'")
    exact = np.full((NUM_CODES,), -1, dtype=np.int16)
    for code_int, label in code_to_label.items():
        if 0 <= int(code_int) < NUM_CODES:
            exact[int(code_int)] = int(label)

    valid_fg_codes = sorted([int(c) for c, lab in code_to_label.items() if int(lab) > 0])
    if not valid_fg_codes:
        raise ValueError("Codebook has no foreground valid codes")

    table = np.zeros((NUM_CODES,), dtype=np.int16)
    correction = np.empty((NUM_CODES,), dtype=object)
    for code in range(NUM_CODES):
        if exact[code] >= 0:
            table[code] = exact[code]
            correction[code] = "exact"
            continue
        bits = code_int_to_bits(code)
        if bits[0] == 0:
            table[code] = 0
            correction[code] = "invalid_root0_to_background"
            continue
        if invalid_strategy == "background":
            table[code] = 0
            correction[code] = "invalid_root1_to_background"
            continue
        candidates = valid_fg_codes
        if prefer_same_group:
            gb = bits[1:5]
            same_group = [c for c in valid_fg_codes if code_int_to_bits(c)[1:5] == gb]
            if same_group:
                candidates = same_group
        best = min(candidates, key=lambda c: (hamming(bits, code_int_to_bits(c)), int(code_to_label[c])))
        table[code] = int(code_to_label[best])
        correction[code] = "invalid_root1_to_nearest_valid_foreground"

    report = {
        "num_valid_codes": int(np.sum(exact >= 0)),
        "num_valid_foreground_codes": int(len(valid_fg_codes)),
        "invalid_strategy": invalid_strategy,
        "prefer_same_group": bool(prefer_same_group),
    }
    return table, report


def parse_thresholds(default_threshold: float, thresholds: str | None = None) -> np.ndarray:
    if thresholds is None or str(thresholds).strip() == "":
        return np.full((NUM_BITS,), float(default_threshold), dtype=np.float32)
    vals = [float(v.strip()) for v in str(thresholds).replace(";", ",").split(",") if v.strip()]
    if len(vals) != NUM_BITS:
        raise ValueError(f"Expected {NUM_BITS} thresholds, got {len(vals)}")
    return np.asarray(vals, dtype=np.float32)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return 1.0 / (1.0 + np.exp(-x))


def normalize_9ch_array(arr: np.ndarray, key: str = "array") -> np.ndarray:
    """Return [9, X, Y, Z] float32 from common channel-first/last forms."""
    a = np.asarray(arr)
    if a.ndim == 5 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 4:
        raise ValueError(f"{key} must be 4D or batch-1 5D, got shape {a.shape}")
    if a.shape[0] == NUM_BITS:
        return a.astype(np.float32, copy=False)
    if a.shape[-1] == NUM_BITS:
        return np.moveaxis(a, -1, 0).astype(np.float32, copy=False)
    raise ValueError(f"{key} must contain 9 channels on first or last axis, got shape {a.shape}")


def load_sem9_prob_or_bits(npz_path: str | Path) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Load one prediction NPZ.

    Returns (prob, bits_if_present, meta), each with channel-first shape.
    """
    p = Path(npz_path)
    arr = np.load(p)
    keys = set(arr.keys())
    meta: Dict[str, Any] = {"source_file": str(p), "input_key": None, "input_kind": None}

    for key in ("sem9_prob", "sem9_probs", "probabilities", "probs", "binary_prob", "binary_probs", "pred_prob", "pred_probs"):
        if key in keys:
            meta.update({"input_key": key, "input_kind": "probability"})
            return normalize_9ch_array(arr[key], key), None, meta
    for key in ("sem9_logits", "binary_logits", "logits", "pred_logits"):
        if key in keys:
            meta.update({"input_key": key, "input_kind": "logits"})
            return sigmoid_np(normalize_9ch_array(arr[key], key)), None, meta
    for key in ("sem9_bits", "pred_bits", "bits", "binary_bits"):
        if key in keys:
            bits = normalize_9ch_array(arr[key], key).astype(np.uint8)
            meta.update({"input_key": key, "input_kind": "bits"})
            return bits.astype(np.float32), bits, meta
    # Separate branches.
    if "root_prob" in keys and "group_prob" in keys and ("leaf_prob" in keys or "inner_prob" in keys):
        leaf_key = "leaf_prob" if "leaf_prob" in keys else "inner_prob"
        root = _normalize_branch(arr["root_prob"], 1, "root_prob")
        group = _normalize_branch(arr["group_prob"], 4, "group_prob")
        leaf = _normalize_branch(arr[leaf_key], 4, leaf_key)
        meta.update({"input_key": f"root_prob,group_prob,{leaf_key}", "input_kind": "probability"})
        return np.concatenate([root, group, leaf], axis=0).astype(np.float32), None, meta
    if "root_logits" in keys and "group_logits" in keys and ("leaf_logits" in keys or "inner_logits" in keys):
        leaf_key = "leaf_logits" if "leaf_logits" in keys else "inner_logits"
        root = sigmoid_np(_normalize_branch(arr["root_logits"], 1, "root_logits"))
        group = sigmoid_np(_normalize_branch(arr["group_logits"], 4, "group_logits"))
        leaf = sigmoid_np(_normalize_branch(arr[leaf_key], 4, leaf_key))
        meta.update({"input_key": f"root_logits,group_logits,{leaf_key}", "input_kind": "logits"})
        return np.concatenate([root, group, leaf], axis=0).astype(np.float32), None, meta

    raise KeyError(f"Unsupported NPZ keys in {p}: {sorted(keys)}")


def _normalize_branch(arr: np.ndarray, channels: int, key: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 5 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 4:
        raise ValueError(f"{key} must be 4D or batch-1 5D, got shape {a.shape}")
    if a.shape[0] == channels:
        return a.astype(np.float32, copy=False)
    if a.shape[-1] == channels:
        return np.moveaxis(a, -1, 0).astype(np.float32, copy=False)
    raise ValueError(f"{key} must have {channels} channels on first or last axis, got shape {a.shape}")


def prob_to_bits_code_int(prob: np.ndarray, thresholds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    prob = normalize_9ch_array(prob, "prob")
    thresholds = np.asarray(thresholds, dtype=np.float32)
    if thresholds.shape != (NUM_BITS,):
        raise ValueError(f"thresholds must have shape (9,), got {thresholds.shape}")
    bits = (prob >= thresholds[:, None, None, None]).astype(np.uint8)
    code_int = np.zeros(prob.shape[1:], dtype=np.uint16)
    for i in range(NUM_BITS):
        code_int = (code_int << 1) | bits[i].astype(np.uint16)
    return bits, code_int


def decode_code_int_array(
    code_int: np.ndarray,
    decode_table: np.ndarray,
    code_to_label: Mapping[int, int],
) -> Tuple[np.ndarray, Dict[str, int]]:
    exact = np.full((NUM_CODES,), -1, dtype=np.int16)
    for c, lab in code_to_label.items():
        exact[int(c)] = int(lab)
    exact_label = exact[code_int]
    invalid = exact_label < 0
    root1 = code_int >= 256
    pred = decode_table[code_int].astype(np.int16, copy=False)
    report = {
        "num_voxels": int(code_int.size),
        "num_exact_code_voxels": int((~invalid).sum()),
        "num_invalid_code_voxels": int(invalid.sum()),
        "num_invalid_root0_voxels": int((invalid & (~root1)).sum()),
        "num_invalid_root1_voxels": int((invalid & root1).sum()),
        "num_output_background_voxels": int((pred == 0).sum()),
    }
    return pred, report


def find_case_file(folder: str | Path, case_id: str, patterns: Sequence[str]) -> Optional[Path]:
    base = Path(folder)
    for pat in patterns:
        p = base / pat.format(case_id=case_id)
        if p.is_file():
            return p
    # Fallback: normalize all files. This is slower but robust.
    for p in sorted(base.glob("*.nii.gz")) + sorted(base.glob("*.nii")) + sorted(base.glob("*.npz")):
        if normalize_case_id(p) == case_id:
            return p
    return None


def list_prediction_npz(folder: str | Path) -> List[Path]:
    base = Path(folder)
    files = sorted(base.glob("*.npz"))
    return [p for p in files if not p.name.endswith("_metadata.npz")]


def safe_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def safe_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
