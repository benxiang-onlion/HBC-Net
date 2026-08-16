#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Prepare minimal files for Fig. 1 HBC illustration
# It selects good/full cases from TotalSegmentator-v2 labelsTs,
# then copies only selected CT, GT label, predicted binary maps,
# decoded prediction, codebook, and dataset.json.
# ============================================================

RAW_ROOT=${RAW_ROOT:-/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117}

PRED_ROOT=${PRED_ROOT:-/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/M0_full_fold0_test89_fast_t075}

CODEBOOK_JSON=${CODEBOOK_JSON:-/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json}

PACK_ROOT=${PACK_ROOT:-/code/hbcnet/fig1_total_pack}

# auto means automatically select good/full cases.
# You can also manually set CASE_ID=s0029 before running.
CASE_ID=${CASE_ID:-auto}

# Number of candidate cases to package when CASE_ID=auto.
N_CASES=${N_CASES:-3}

mkdir -p "${PACK_ROOT}"

echo "============================================================"
echo "Preparing Fig. 1 package"
echo "RAW_ROOT=${RAW_ROOT}"
echo "PRED_ROOT=${PRED_ROOT}"
echo "CODEBOOK_JSON=${CODEBOOK_JSON}"
echo "PACK_ROOT=${PACK_ROOT}"
echo "CASE_ID=${CASE_ID}"
echo "N_CASES=${N_CASES}"
echo "============================================================"

python - <<PY
import os
import glob
import json
import shutil
import csv
import zipfile
from pathlib import Path

RAW_ROOT = Path("${RAW_ROOT}")
PRED_ROOT = Path("${PRED_ROOT}")
CODEBOOK_JSON = Path("${CODEBOOK_JSON}")
PACK_ROOT = Path("${PACK_ROOT}")
CASE_ID = "${CASE_ID}"
N_CASES = int("${N_CASES}")

imagesTs = RAW_ROOT / "imagesTs"
labelsTs = RAW_ROOT / "labelsTs"
dataset_json = RAW_ROOT / "dataset.json"

PACK_ROOT.mkdir(parents=True, exist_ok=True)
(PACK_ROOT / "imagesTs").mkdir(exist_ok=True)
(PACK_ROOT / "labelsTs").mkdir(exist_ok=True)
(PACK_ROOT / "pred_binary_npz").mkdir(exist_ok=True)
(PACK_ROOT / "decoded_pred").mkdir(exist_ok=True)
(PACK_ROOT / "configs").mkdir(exist_ok=True)

def read_nifti_array(path):
    # Prefer SimpleITK because nnUNet environments often have it.
    try:
        import SimpleITK as sitk
        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img)
        return arr
    except Exception:
        pass

    try:
        import nibabel as nib
        arr = nib.load(str(path)).get_fdata()
        return arr
    except Exception as e:
        raise RuntimeError(f"Failed to read NIfTI {path}: {e}")

def rank_cases():
    label_files = sorted(labelsTs.glob("*.nii.gz"))
    rows = []

    for lab in label_files:
        case_id = lab.name.replace(".nii.gz", "")
        img = imagesTs / f"{case_id}_0000.nii.gz"
        if not img.exists():
            continue

        try:
            arr = read_nifti_array(lab)
            labels = sorted([int(x) for x in set(arr.reshape(-1).astype("int32").tolist()) if int(x) > 0])
            n_labels = len(labels)
            fg_voxels = int((arr > 0).sum())
            shape = tuple(int(x) for x in arr.shape)
            min_shape = min(shape)
            max_shape = max(shape)

            # Heuristic:
            # more present labels + larger field-of-view + foreground volume.
            score = n_labels * 1000000 + min_shape * 1000 + max_shape + min(fg_voxels // 10000, 9999)

            rows.append({
                "case_id": case_id,
                "label_file": str(lab),
                "image_file": str(img),
                "n_present_labels": n_labels,
                "fg_voxels": fg_voxels,
                "shape": "x".join(map(str, shape)),
                "score": score,
            })
        except Exception as e:
            rows.append({
                "case_id": case_id,
                "label_file": str(lab),
                "image_file": str(img),
                "n_present_labels": -1,
                "fg_voxels": -1,
                "shape": "read_error",
                "score": -1,
                "error": repr(e),
            })

    rows = sorted(rows, key=lambda r: r["score"], reverse=True)
    return rows

rows = rank_cases()

candidate_csv = PACK_ROOT / "candidate_cases_ranked.csv"
with open(candidate_csv, "w", newline="") as f:
    fieldnames = ["case_id", "n_present_labels", "fg_voxels", "shape", "score", "image_file", "label_file"]
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

print(f"[Saved] {candidate_csv}")

if CASE_ID != "auto":
    selected = [CASE_ID]
else:
    # Prefer s0029 if available because it is a full-size representative case in your previous evaluation.
    case_ids = [r["case_id"] for r in rows if r["score"] > 0]
    selected = []
    if "s0029" in case_ids:
        selected.append("s0029")
    for cid in case_ids:
        if cid not in selected:
            selected.append(cid)
        if len(selected) >= N_CASES:
            break

print("Selected cases:", selected)

def copy_if_exists(src, dst_dir, new_name=None):
    src = Path(src)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"[Missing] {src}")
        return None
    dst = dst_dir / (new_name if new_name else src.name)
    shutil.copy2(src, dst)
    print(f"[Copied] {src} -> {dst}")
    return dst

def find_first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(str(p), recursive=True))
        if hits:
            return Path(hits[0])
    return None

manifest_rows = []

for cid in selected:
    img = imagesTs / f"{cid}_0000.nii.gz"
    lab = labelsTs / f"{cid}.nii.gz"

    img_dst = copy_if_exists(img, PACK_ROOT / "imagesTs")
    lab_dst = copy_if_exists(lab, PACK_ROOT / "labelsTs")

    npz = find_first([
        PRED_ROOT / "01_prediction" / "binary_npz" / f"{cid}_sem9_prob.npz",
        PRED_ROOT / "01_prediction" / "binary_npz" / f"{cid}*.npz",
        PRED_ROOT / "**" / f"{cid}*_sem9_prob.npz",
        PRED_ROOT / "**" / f"{cid}*.npz",
    ])
    npz_dst = copy_if_exists(npz, PACK_ROOT / "pred_binary_npz") if npz else None

    decoded = find_first([
        PRED_ROOT / "02_decode" / f"{cid}.nii.gz",
        PRED_ROOT / "02_decode" / f"{cid}*.nii.gz",
        PRED_ROOT / "02_decode" / "**" / f"{cid}*.nii.gz",
    ])
    decoded_dst = copy_if_exists(decoded, PACK_ROOT / "decoded_pred") if decoded else None

    manifest_rows.append({
        "case_id": cid,
        "image": str(img_dst) if img_dst else "",
        "gt_label": str(lab_dst) if lab_dst else "",
        "binary_npz": str(npz_dst) if npz_dst else "",
        "decoded_prediction": str(decoded_dst) if decoded_dst else "",
    })

copy_if_exists(dataset_json, PACK_ROOT / "configs")
copy_if_exists(CODEBOOK_JSON, PACK_ROOT / "configs")

decode_report = PRED_ROOT / "02_decode" / "decode_invalid_code_report.csv"
if decode_report.exists():
    copy_if_exists(decode_report, PACK_ROOT / "configs")

# Write manifest CSV and Excel.
manifest_csv = PACK_ROOT / "fig1_manifest.csv"
with open(manifest_csv, "w", newline="") as f:
    fieldnames = ["case_id", "image", "gt_label", "binary_npz", "decoded_prediction"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for r in manifest_rows:
        writer.writerow(r)

print(f"[Saved] {manifest_csv}")

try:
    import pandas as pd
    xlsx_path = PACK_ROOT / "fig1_manifest.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame(manifest_rows).to_excel(writer, index=False, sheet_name="case_files")
        pd.DataFrame(rows).to_excel(writer, index=False, sheet_name="candidate_cases")

        panel_rows = [
            {"panel": "A", "content": "Original CT and ground-truth multi-class segmentation", "source": "imagesTs + labelsTs"},
            {"panel": "B", "content": "Foreground binary map", "source": "GT label or predicted bit 0"},
            {"panel": "C", "content": "Hierarchical binary encoding schematic", "source": "codebook JSON + 9-bit template"},
            {"panel": "D", "content": "Predicted bit maps and decoded segmentation", "source": "binary npz + decoded prediction"},
        ]
        pd.DataFrame(panel_rows).to_excel(writer, index=False, sheet_name="figure_panels")

    print(f"[Saved] {xlsx_path}")
except Exception as e:
    print(f"[Warning] Could not write Excel manifest: {e}")

zip_path = PACK_ROOT.with_suffix(".zip")
if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(PACK_ROOT):
        for fn in files:
            path = Path(root) / fn
            z.write(path, arcname=str(path.relative_to(PACK_ROOT.parent)))

print(f"[Saved ZIP] {zip_path}")
print("Done.")
PY

echo "============================================================"
echo "Package ready:"
echo "${PACK_ROOT}"
echo "${PACK_ROOT}.zip"
echo "Candidate ranking:"
echo "${PACK_ROOT}/candidate_cases_ranked.csv"
echo "============================================================"
