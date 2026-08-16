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
from totalsegmentator.map_to_binary import class_map


def read_meta(meta_csv: Path):
    train, val, test = [], [], []

    with meta_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames is None:
            raise RuntimeError(f"Cannot read header from {meta_csv}")

        reader.fieldnames = [x.strip().lstrip("\ufeff") for x in reader.fieldnames]
        fieldnames = reader.fieldnames

        if "image_id" not in fieldnames:
            raise RuntimeError(f"Cannot find image_id column. Detected columns: {fieldnames}")
        if "split" not in fieldnames:
            raise RuntimeError(f"Cannot find split column. Detected columns: {fieldnames}")

        for row in reader:
            row = {k.strip().lstrip("\ufeff"): v for k, v in row.items()}
            sid = str(row["image_id"]).strip()
            split = str(row["split"]).strip().lower()

            if split == "train":
                train.append(sid)
            elif split in {"val", "validation"}:
                val.append(sid)
            elif split == "test":
                test.append(sid)

    return train, val, test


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

    # Read binary masks as array proxy instead of get_fdata() to avoid float64 allocation.
    for label_id in sorted(id_to_name.keys()):
        name = id_to_name[label_id]
        mask_path = seg_dir / f"{name}.nii.gz"
        if not mask_path.exists():
            continue

        mask_img = nib.load(str(mask_path))
        mask = np.asanyarray(mask_img.dataobj)
        combined[mask > 0] = int(label_id)

    header = ref.header.copy()
    header.set_data_dtype(np.uint8)

    tmp = out_label.with_name(out_label.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(combined, ref.affine, header), str(tmp))
    tmp.replace(out_label)

    return "ok"


def process_case(
    sid: str,
    split: str,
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

    if split in {"train", "val"}:
        img_out = out_dir / "imagesTr" / f"{sid}_0000.nii.gz"
        lab_out = out_dir / "labelsTr" / f"{sid}.nii.gz"
    elif split == "test":
        img_out = out_dir / "imagesTs" / f"{sid}_0000.nii.gz"
        lab_out = out_dir / "labelsTs" / f"{sid}.nii.gz"
    else:
        raise ValueError(split)

    if not ct_path.exists():
        raise FileNotFoundError(ct_path)

    if not (resume and img_out.exists()):
        safe_link_or_copy(ct_path, img_out, link_images=link_images)

    # For training, labels are required. For test, only create labels if caller included test.
    status = combine_masks_fast(subject_dir, lab_out, id_to_name, resume=resume)

    return sid, status


def write_dataset_json(out_dir: Path, dataset_name: str, id_to_name: dict[int, str], num_training: int):
    labels = {"background": 0}
    for label_id in sorted(id_to_name.keys()):
        labels[id_to_name[label_id]] = int(label_id)

    js = {
        "channel_names": {"0": "CT"},
        "labels": labels,
        "numTraining": int(num_training),
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "description": "TotalSegmentator total CT task converted to nnU-Net v2 format",
        "reference": "https://zenodo.org/records/10047292",
        "licence": "CC-BY-4.0",
        "release": "2.0.1",
    }

    (out_dir / "dataset.json").write_text(json.dumps(js, indent=4), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--totalseg_dir", required=True)
    ap.add_argument("--nnunet_raw", default="/code/hbcnet/data/nnUNet_raw")
    ap.add_argument("--nnunet_preprocessed", default="/code/hbcnet/data/nnUNet_preprocessed")
    ap.add_argument("--dataset_id", type=int, default=401)
    ap.add_argument("--dataset_name", default="TotalSegmentator117")
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--link_images", action="store_true", help="Use symlink for CT images instead of copying")
    ap.add_argument("--resume", action="store_true", help="Skip cases whose output label already exists")
    ap.add_argument("--skip_test", action="store_true", help="Do not convert test set; training does not need it")
    args = ap.parse_args()

    totalseg_dir = Path(args.totalseg_dir)
    meta_csv = totalseg_dir / "meta.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(meta_csv)

    id_to_name = {int(k): str(v) for k, v in class_map["total"].items()}
    print(f"TotalSegmentator total classes: {len(id_to_name)}")

    train, val, test = read_meta(meta_csv)

    if args.max_cases > 0:
        train = train[:args.max_cases]
        val = val[:max(1, args.max_cases // 10)]
        test = test[:max(1, args.max_cases // 10)]

    if args.skip_test:
        test = []

    trainval = train + val

    out_name = f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    out_dir = Path(args.nnunet_raw) / out_name
    pre_dir = Path(args.nnunet_preprocessed) / out_name

    for sub in ["imagesTr", "labelsTr", "imagesTs", "labelsTs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    write_dataset_json(out_dir, out_name, id_to_name, len(trainval))

    splits = [{"train": train, "val": val}]
    (pre_dir / "splits_final.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    jobs = []
    for sid in train:
        jobs.append((sid, "train"))
    for sid in val:
        jobs.append((sid, "val"))
    for sid in test:
        jobs.append((sid, "test"))

    print(f"train={len(train)}, val={len(val)}, test={len(test)}")
    print(f"Output: {out_dir}")
    print(f"num_workers={args.num_workers}, link_images={args.link_images}, resume={args.resume}, skip_test={args.skip_test}")

    worker = partial(
        process_case,
        totalseg_dir=str(totalseg_dir),
        out_dir=str(out_dir),
        id_to_name=id_to_name,
        link_images=args.link_images,
        resume=args.resume,
    )

    if args.num_workers <= 1:
        for sid, split in tqdm(jobs, desc="Converting"):
            worker(sid=sid, split=split)
    else:
        with Pool(processes=args.num_workers) as pool:
            for _ in tqdm(
                pool.starmap(worker, jobs),
                total=len(jobs),
                desc="Converting",
            ):
                pass

    print("Done.")
    print(f"dataset.json: {out_dir / 'dataset.json'}")
    print(f"splits_final.json: {pre_dir / 'splits_final.json'}")


if __name__ == "__main__":
    main()
