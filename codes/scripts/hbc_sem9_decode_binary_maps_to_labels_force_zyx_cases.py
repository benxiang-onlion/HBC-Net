#!/usr/bin/env python
from __future__ import annotations

"""Decode thresholded HBC-Sem9 binary maps to TotalSegmentator class labels.

Input is the `binary_npz` folder produced by hbc_sem9_predict_binary_maps_nnunet.py
or any folder containing NPZ files with one of these keys:
  sem9_prob / probabilities / logits / sem9_bits.

The decoder is matched to HBCSemantic9CodebookTotalSeg: bit0=root, bit1-4 group
ordinary binary, bit5-8 leaf Gray code. It directly parses the codebook JSON's
`label_codes: {label: {group, inner, name}}` format.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from itertools import permutations

import numpy as np
from tqdm import tqdm

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None

from hbc_sem9_test_utils import (
    BIT_NAMES,
    NUM_BITS,
    NUM_CODES,
    decode_code_int_array,
    find_case_file,
    list_prediction_npz,
    load_hbc_sem9_codebook,
    load_sem9_prob_or_bits,
    make_decode_table,
    normalize_case_id,
    parse_thresholds,
    prob_to_bits_code_int,
)


def _reorient_array_to_reference_shape(arr: np.ndarray, ref_shape: Tuple[int, ...], case_hint: str = "") -> Tuple[np.ndarray, str]:
    """Return arr in nibabel XYZ voxel order to match the reference image shape.

    Internally nnU-Net/SimpleITK-style arrays are commonly kept as ZYX, while
    nibabel exposes NIfTI data as XYZ. If a ZYX array is written directly with
    nibabel, evaluation will see a shape such as (Z, Y, X) instead of (X, Y, Z).
    This helper fixes the common transpose before saving decoded labels/bits.

    Extra patch:
    For cases with X == Z, shape checking cannot detect ZYX-vs-XYZ mistakes.
    Set HBC_FORCE_ZYX_TO_XYZ_CASES="s0735 s0505 ..." to force transpose(2,1,0).
    """
    force_cases = set(os.environ.get("HBC_FORCE_ZYX_TO_XYZ_CASES", "").replace(",", " ").split())
    case_id = str(case_hint)
    for suf in [".nii.gz", ".nii"]:
        if case_id.endswith(suf):
            case_id = case_id[: -len(suf)]

    if arr.ndim == 3 and case_id in force_cases:
        arr_p = arr.transpose(2, 1, 0)
        if tuple(arr_p.shape) == tuple(ref_shape):
            return arr_p, "force_zyx_to_xyz"

    if tuple(arr.shape) == tuple(ref_shape):
        return arr, "none"
    if arr.ndim == 3 and tuple(arr.shape[::-1]) == tuple(ref_shape):
        return arr.transpose(2, 1, 0), "zyx_to_xyz"
    if arr.ndim == len(ref_shape):
        for perm in permutations(range(arr.ndim)):
            if perm == tuple(range(arr.ndim)):
                continue
            arr_p = arr.transpose(perm)
            if tuple(arr_p.shape) == tuple(ref_shape):
                return arr_p, "perm_" + "".join(map(str, perm))
    return arr, "unmatched"


def _save_nifti_like(arr: np.ndarray, reference_path: Path | None, out_path: Path):
    if nib is None:
        raise RuntimeError("nibabel is required to save NIfTI files")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if reference_path is not None and reference_path.is_file():
        ref = nib.load(str(reference_path))
        ref_shape = tuple(ref.shape[: arr.ndim])
        arr_to_save, orient_note = _reorient_array_to_reference_shape(arr, ref_shape, out_path.name)
        if orient_note != "none":
            print(f"[HBC decode] orientation save fix for {out_path.name}: array {tuple(arr.shape)} -> {tuple(arr_to_save.shape)} using {orient_note}; reference shape={ref_shape}")
        header = ref.header.copy()
        header.set_data_dtype(arr_to_save.dtype)
        img = nib.Nifti1Image(arr_to_save, ref.affine, header)
    else:
        arr_to_save = arr
        img = nib.Nifti1Image(arr_to_save, np.eye(4))
    nib.save(img, str(out_path))


def _component_filter_one_label(mask: np.ndarray, label: int, name: str, category: str, connectivity: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    try:
        from scipy import ndimage as ndi
    except Exception as e:  # pragma: no cover
        raise RuntimeError("scipy is required for connected-component postprocessing") from e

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
    largest = int(sizes.max())
    cat = category.lower()

    # Conservative, category-aware thresholds. They remove tiny islands but never
    # delete the last component of a predicted class.
    if cat == "organs":
        thr = int(max(100, min(3000, 0.001 * largest)))
    elif cat == "vessels":
        thr = int(max(10, min(300, 0.003 * largest)))
    elif cat == "vertebrae":
        thr = int(max(20, min(500, 0.003 * largest)))
    elif cat == "ribs":
        thr = int(max(10, min(200, 0.005 * largest)))
    elif cat == "muscles":
        thr = int(max(50, min(1000, 0.002 * largest)))
    else:
        thr = int(max(10, min(200, 0.005 * largest)))

    keep = sizes >= thr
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


def apply_decoded_cc_filter(pred: np.ndarray, label_infos: Mapping[int, Any], connectivity: int = 26) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    out = pred.copy()
    rows: List[Dict[str, Any]] = []
    for lab in sorted(int(x) for x in np.unique(pred) if int(x) > 0):
        info = label_infos.get(lab)
        name = info.name if info is not None else f"label_{lab}"
        category = info.category if info is not None else "Other"
        mask = pred == lab
        keep, report = _component_filter_one_label(mask, lab, name, category, connectivity)
        out[mask] = 0
        out[keep] = lab
        row = {"label": lab, "name": name, "category": category}
        row.update(report)
        rows.append(row)
    return out.astype(np.int16, copy=False), rows


def apply_bit_cc_filter(bits: np.ndarray, min_size: int, connectivity: int = 26) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    if min_size <= 0:
        return bits, []
    try:
        from scipy import ndimage as ndi
    except Exception as e:  # pragma: no cover
        raise RuntimeError("scipy is required for --bit_cc_min_size") from e
    if connectivity == 6:
        structure = ndi.generate_binary_structure(3, 1)
    elif connectivity == 18:
        structure = ndi.generate_binary_structure(3, 2)
    else:
        structure = np.ones((3, 3, 3), dtype=bool)
    out = bits.copy()
    rows: List[Dict[str, Any]] = []
    for b in range(bits.shape[0]):
        cc, n = ndi.label(bits[b] > 0, structure=structure)
        if n == 0:
            rows.append({"bit": b, "bit_name": BIT_NAMES[b], "components": 0, "removed_components": 0, "removed_voxels": 0})
            continue
        sizes = np.bincount(cc.ravel())[1:]
        keep = sizes >= int(min_size)
        # Do not erase a bit entirely if present.
        if not np.any(keep):
            keep[np.argmax(sizes)] = True
        keep_ids = np.where(keep)[0] + 1
        keep_mask = np.isin(cc, keep_ids)
        removed_voxels = int(((bits[b] > 0) & (~keep_mask)).sum())
        out[b] = keep_mask.astype(np.uint8)
        rows.append({
            "bit": b,
            "bit_name": BIT_NAMES[b],
            "components": int(n),
            "kept_components": int(len(keep_ids)),
            "removed_components": int(n - len(keep_ids)),
            "removed_voxels": removed_voxels,
            "threshold": int(min_size),
        })
    return out, rows


def process_one_case(
    npz_path_str: str,
    out_dir_str: str,
    thresholds_list: List[float],
    decode_table_list: List[int],
    code_to_label_items: List[Tuple[int, int]],
    label_info_payload: Dict[int, Dict[str, Any]],
    reference_images_dir: str | None,
    labels_dir: str | None,
    save_bits_nii: bool,
    save_invalid_mask: bool,
    save_npz: bool,
    bit_cc_min_size: int,
    decoded_cc: bool,
    connectivity: int,
) -> Dict[str, Any]:
    npz_path = Path(npz_path_str)
    out_dir = Path(out_dir_str)
    thresholds = np.asarray(thresholds_list, dtype=np.float32)
    decode_table = np.asarray(decode_table_list, dtype=np.int16)
    code_to_label = {int(k): int(v) for k, v in code_to_label_items}
    label_infos = {int(k): type("Obj", (), v)() for k, v in label_info_payload.items()}

    case_id = normalize_case_id(npz_path)
    prob, bits_present, meta = load_sem9_prob_or_bits(npz_path)
    if bits_present is not None:
        bits = bits_present.astype(np.uint8)
        # Build code_int directly from bits to avoid thresholding exact bit maps.
        code_int = np.zeros(bits.shape[1:], dtype=np.uint16)
        for i in range(NUM_BITS):
            code_int = (code_int << 1) | bits[i].astype(np.uint16)
    else:
        bits, code_int = prob_to_bits_code_int(prob, thresholds)

    bit_cc_rows: List[Dict[str, Any]] = []
    if bit_cc_min_size > 0:
        bits, bit_cc_rows = apply_bit_cc_filter(bits, min_size=bit_cc_min_size, connectivity=connectivity)
        code_int = np.zeros(bits.shape[1:], dtype=np.uint16)
        for i in range(NUM_BITS):
            code_int = (code_int << 1) | bits[i].astype(np.uint16)
        for r in bit_cc_rows:
            r["case_id"] = case_id

    pred_raw, report = decode_code_int_array(code_int, decode_table, code_to_label)
    pred = pred_raw
    decoded_cc_rows: List[Dict[str, Any]] = []
    if decoded_cc:
        pred, decoded_cc_rows = apply_decoded_cc_filter(pred_raw, label_infos, connectivity=connectivity)
        for r in decoded_cc_rows:
            r["case_id"] = case_id

    ref_path = None
    if reference_images_dir is not None:
        ref_path = find_case_file(reference_images_dir, case_id, ["{case_id}_0000.nii.gz", "{case_id}_0000.nii", "{case_id}.nii.gz", "{case_id}.nii"])
    if ref_path is None and labels_dir is not None:
        ref_path = find_case_file(labels_dir, case_id, ["{case_id}.nii.gz", "{case_id}.nii"])

    decoded_nii = out_dir / "decoded_labels" / f"{case_id}.nii.gz"
    _save_nifti_like(pred.astype(np.int16, copy=False), ref_path, decoded_nii)

    if save_bits_nii:
        for b, name in enumerate(BIT_NAMES):
            _save_nifti_like(bits[b].astype(np.uint8), ref_path, out_dir / "decoded_input_bits" / name / f"{case_id}_{name}.nii.gz")

    out_npz = None
    if save_npz:
        out_npz = out_dir / "decoded_npz" / f"{case_id}_decoded.npz"
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "pred_label": pred.astype(np.int16, copy=False),
            "pred_label_raw_decode": pred_raw.astype(np.int16, copy=False),
            "sem9_bits": bits.astype(np.uint8, copy=False),
            "code_int": code_int.astype(np.uint16, copy=False),
        }
        if save_invalid_mask:
            exact = np.full((NUM_CODES,), -1, dtype=np.int16)
            for c, lab in code_to_label.items():
                exact[int(c)] = int(lab)
            payload["invalid_code_mask"] = (exact[code_int] < 0)
        np.savez_compressed(out_npz, **payload)

    decode_row = {
        "case_id": case_id,
        "source_npz": str(npz_path),
        "input_key": meta.get("input_key"),
        "input_kind": meta.get("input_kind"),
        "decoded_nii": str(decoded_nii),
        "decoded_npz": str(out_npz) if out_npz is not None else "",
    }
    decode_row.update(report)
    decode_row["invalid_code_rate"] = float(report["num_invalid_code_voxels"] / max(1, report["num_voxels"]))
    decode_row["invalid_root1_rate"] = float(report["num_invalid_root1_voxels"] / max(1, report["num_voxels"]))

    return {
        "decode_row": decode_row,
        "bit_cc_rows": bit_cc_rows,
        "decoded_cc_rows": decoded_cc_rows,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Decode HBC-Sem9 binary maps to class-label NIfTI files.")
    ap.add_argument("--binary_npz_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--codebook_json", default="/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json")
    ap.add_argument("--dataset_json", default="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/dataset.json")
    ap.add_argument("--reference_images_dir", default="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/imagesTs")
    ap.add_argument("--labels_dir", default="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs")
    ap.add_argument("--category_override_csv", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--invalid_strategy", choices=["nearest", "background"], default="nearest")
    ap.add_argument("--no_prefer_same_group", action="store_true")
    ap.add_argument("--bit_cc_min_size", type=int, default=0, help="Optional independent binary-bit CC min size. 0 disables it.")
    ap.add_argument("--decoded_cc", action="store_true", help="Apply conservative CC filtering after class decode")
    ap.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=26)
    ap.add_argument("--save_bits_nii", action="store_true")
    ap.add_argument("--save_invalid_mask", action="store_true")
    ap.add_argument("--save_npz", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    binary_npz_dir = Path(args.binary_npz_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    codebook_json = args.codebook_json if args.codebook_json and Path(args.codebook_json).is_file() else None
    code_to_label, label_infos, codebook_meta = load_hbc_sem9_codebook(
        codebook_json=codebook_json,
        dataset_json=args.dataset_json,
        category_override_csv=args.category_override_csv,
    )
    decode_table, table_report = make_decode_table(
        code_to_label,
        invalid_strategy=args.invalid_strategy,
        prefer_same_group=not args.no_prefer_same_group,
    )
    thresholds = parse_thresholds(args.threshold, args.thresholds)
    files = list_prediction_npz(binary_npz_dir)
    if not files:
        raise RuntimeError(f"No NPZ files found in {binary_npz_dir}")

    label_payload = {
        int(k): {
            "label": int(v.label),
            "name": v.name,
            "group": int(v.group),
            "inner": int(v.inner),
            "category": v.category,
        }
        for k, v in label_infos.items()
    }

    with (out_dir / "decode_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "binary_npz_dir": str(binary_npz_dir),
                "output_dir": str(out_dir),
                "bit_order": BIT_NAMES,
                "thresholds": thresholds.tolist(),
                "invalid_strategy": args.invalid_strategy,
                "prefer_same_group": not args.no_prefer_same_group,
                "bit_cc_min_size": int(args.bit_cc_min_size),
                "decoded_cc": bool(args.decoded_cc),
                "connectivity": int(args.connectivity),
                "codebook": codebook_meta,
                "decode_table": table_report,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    all_decode: List[Dict[str, Any]] = []
    all_bit_cc: List[Dict[str, Any]] = []
    all_decoded_cc: List[Dict[str, Any]] = []

    worker_count = max(1, int(args.num_workers))
    common = dict(
        out_dir_str=str(out_dir),
        thresholds_list=thresholds.tolist(),
        decode_table_list=decode_table.astype(int).tolist(),
        code_to_label_items=[(int(k), int(v)) for k, v in code_to_label.items()],
        label_info_payload=label_payload,
        reference_images_dir=args.reference_images_dir,
        labels_dir=args.labels_dir,
        save_bits_nii=bool(args.save_bits_nii),
        save_invalid_mask=bool(args.save_invalid_mask),
        save_npz=bool(args.save_npz),
        bit_cc_min_size=int(args.bit_cc_min_size),
        decoded_cc=bool(args.decoded_cc),
        connectivity=int(args.connectivity),
    )

    if worker_count == 1:
        for p in tqdm(files, desc="Decode HBC-Sem9"):
            r = process_one_case(str(p), **common)
            all_decode.append(r["decode_row"])
            all_bit_cc.extend(r["bit_cc_rows"])
            all_decoded_cc.extend(r["decoded_cc_rows"])
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as ex:
            futures = [ex.submit(process_one_case, str(p), **common) for p in files]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Decode HBC-Sem9"):
                r = fut.result()
                all_decode.append(r["decode_row"])
                all_bit_cc.extend(r["bit_cc_rows"])
                all_decoded_cc.extend(r["decoded_cc_rows"])

    all_decode = sorted(all_decode, key=lambda x: x["case_id"])
    write_csv(out_dir / "decode_invalid_code_report.csv", all_decode)
    write_csv(out_dir / "bit_connected_component_report.csv", all_bit_cc)
    write_csv(out_dir / "decoded_connected_component_report.csv", all_decoded_cc)

    invalid_rates = [float(r["invalid_code_rate"]) for r in all_decode]
    invalid_root1_rates = [float(r["invalid_root1_rate"]) for r in all_decode]
    summary = {
        "num_cases": len(all_decode),
        "mean_invalid_code_rate": float(np.mean(invalid_rates)) if invalid_rates else float("nan"),
        "mean_invalid_root1_rate": float(np.mean(invalid_root1_rates)) if invalid_root1_rates else float("nan"),
        "decoded_labels_dir": str(out_dir / "decoded_labels"),
        "decode_report_csv": str(out_dir / "decode_invalid_code_report.csv"),
    }
    with (out_dir / "summary_decode.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Decoded labels saved to: {out_dir / 'decoded_labels'}")
    print(f"Mean invalid code rate: {summary['mean_invalid_code_rate']:.6f}")
    print(f"Decode report: {out_dir / 'decode_invalid_code_report.csv'}")


if __name__ == "__main__":
    main()
