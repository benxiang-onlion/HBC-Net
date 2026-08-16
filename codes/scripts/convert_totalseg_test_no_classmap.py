#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm


def read_test_ids(meta_csv: Path):
    test = []

    with meta_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames is None:
            raise RuntimeError(f"Cannot read header from {meta_csv}")

        reader.fieldnames = [x.strip().lstrip("\ufeff") for x in reader.fieldnames]

        if "image_id" not in reader.fieldnames:
            raise RuntimeError(f"Cannot find image_id column. Detected columns: {reader.fieldnames}")
        if "split" not in reader.fieldnames:
            raise RuntimeError(f"Cannot find split column. Detected columns: {reader.fieldnames}")

        for row in reader:
            row = {k.strip().lstrip("\ufeff"): v for k, v in row.items()}
            sid = str(row["image_id"]).strip()
            split = str(row["split"]).strip().lower()

            if split == "test":
                test.append(sid)

    return test


def read_id_to_name_from_dataset_json(dataset_json: Path):
    if not dataset_json.exists():
        raise FileNotFoundError(
            f"{dataset_json} not found. "
            "You need the dataset.json created when train/val was converted."
        )

    js = json.loads(dataset_json.read_text(encoding="utf-8"))
    labels = js["labels"]

    id_to_name = {}
    for name, label_id in labels.items():
        if name == "background":
            continue

        if not isinstance(label_id, int):
            raise RuntimeError(
                f"Unsupported label format in dataset.json: {name}: {label_id}. "
                "This script expects normal nnU-Net labels, not region labels."
            )

        id_to_name[int(label_id)] = str(name)

    if len(id_to_name) == 0:
        raise RuntimeError(f"No foreground labels found in {dataset_json}")

    return id_to_name


def safe_link_or_copy(src: Path, dst: Path, link_images: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        return

    if link_images:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copyfile(src, dst)


def combine_masks_fast(subject_dir: Path, out_label: Path, id_to_name: dict[int, str], resume: bool):
    if resume and out_label.exists():
        return "skip_label_exists"

    ct_path = subject_dir / "ct.nii.gz"
    seg_dir = subject_dir / "segmentations"

    if not ct_path.exists():
        raise FileNotFoundError(ct_path)
    if not seg_dir.is_dir():
        raise FileNotFoundError(seg_dir)

    ref = nib.load(str(ct_path))
    combined = np.zeros(ref.shape, dtype=np.uint8)

    missing = []

    for label_id in sorted(id_to_name.keys()):
        name = id_to_name[label_id]
        mask_path = seg_dir / f"{name}.nii.gz"

        if not mask_path.exists():
            missing.append(name)
            continue

        mask_img = nib.load(str(mask_path))
        mask = np.asanyarray(mask_img.dataobj)
        combined[mask > 0] = int(label_id)

    header = ref.header.copy()
    header.set_data_dtype(np.uint8)

    out_label.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_label.with_name(out_label.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(combined, ref.affine, header), str(tmp))
    tmp.replace(out_label)

    if missing:
        return f"ok_missing_{len(missing)}"
    return "ok"


def process_case(
    sid: str,
    totalseg_dir: str,
    out_dir: str,
    id_to_name: dict[int, str],
    link_images: bool,
    resume: bool,
):
    totalseg_dir = Path(totalseg_dir)
    out_dir = Path(out_dir)

    subject_dir = totalseg_dir / sid
    ct_path = subject_dir / "ct.nii.gz"

    img_out = out_dir / "imagesTs" / f"{sid}_0000.nii.gz"
    lab_out = out_dir / "labelsTs" / f"{sid}.nii.gz"

    if not ct_path.exists():
        raise FileNotFoundError(ct_path)

    if not (resume and img_out.exists()):
        safe_link_or_copy(ct_path, img_out, link_images=link_images)

    status = combine_masks_fast(subject_dir, lab_out, id_to_name, resume=resume)

    return sid, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--totalseg_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--link_images", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    totalseg_dir = Path(args.totalseg_dir)
    out_dir = Path(args.out_dir)

    meta_csv = totalseg_dir / "meta.csv"
    dataset_json = out_dir / "dataset.json"

    test_ids = read_test_ids(meta_csv)
    id_to_name = read_id_to_name_from_dataset_json(dataset_json)

    (out_dir / "imagesTs").mkdir(parents=True, exist_ok=True)
    (out_dir / "labelsTs").mkdir(parents=True, exist_ok=True)

    print(f"Test cases: {len(test_ids)}")
    print(f"Labels loaded from dataset.json: {len(id_to_name)}")
    print(f"Output imagesTs: {out_dir / 'imagesTs'}")
    print(f"Output labelsTs: {out_dir / 'labelsTs'}")
    print(f"num_workers={args.num_workers}, link_images={args.link_images}, resume={args.resume}")

    worker = partial(
        process_case,
        totalseg_dir=str(totalseg_dir),
        out_dir=str(out_dir),
        id_to_name=id_to_name,
        link_images=args.link_images,
        resume=args.resume,
    )

    if args.num_workers <= 1:
        results = []
        for sid in tqdm(test_ids, desc="Converting test set"):
            results.append(worker(sid))
    else:
        with Pool(processes=args.num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(worker, test_ids),
                    total=len(test_ids),
                    desc="Converting test set",
                )
            )

    status_count = {}
    for _, status in results:
        status_count[status] = status_count.get(status, 0) + 1

    print("Status summary:")
    for k, v in sorted(status_count.items()):
        print(f"  {k}: {v}")

    print("Done.")


if __name__ == "__main__":
    main()