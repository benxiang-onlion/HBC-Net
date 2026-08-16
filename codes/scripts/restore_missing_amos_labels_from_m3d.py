#!/usr/bin/env python3
"""
Recover missing AMOS22 validation labels from the M3D-Seg 0002.zip derivative.

Safety design:
1) Does NOT extract the full 6.2 GB archive.
2) Reconstructs M3D sparse 15-channel masks without densifying all 15 channels.
3) Converts channel i -> AMOS label i+1.
4) M3D masks are stored after RAS orientation. This script transforms them back
   to the voxel orientation of the target NIfTI image and saves with that image's
   affine/header.
5) Before writing any missing labels, it verifies the reconstruction on N
   already-existing labels and requires exact voxel equality by default.

Requirements:
    numpy scipy nibabel

Example:
    python restore_missing_amos_labels_from_m3d.py \
      --m3d-zip /code/hbcnet/data/raw_downloads/M3D-Seg/M3D_Seg/0002.zip \
      --images-dir /code/hbcnet/data/raw_downloads/amos22_ct_nifti/valid/imagesVa \
      --labels-dir /code/hbcnet/data/raw_downloads/amos22_ct_nifti/valid/labelsVa \
      --cases-file missing_valid_labels.txt \
      --verify-n 10
"""

import argparse
import ast
import gc
import io
import re
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import sparse


DEFAULT_MISSING_CASES = [
    "amos_0233",
    "amos_0365",
    "amos_0368",
    "amos_0372",
    "amos_0373",
    "amos_0377",
    "amos_0385",
    "amos_0397",
    "amos_0399",
    "amos_0409",
]


def nii_case_id(path: Path) -> str:
    name = path.name
    if not name.endswith(".nii.gz"):
        raise ValueError(f"Expected .nii.gz: {path}")
    return name[:-7]


def build_mask_member_map(zf: zipfile.ZipFile):
    """
    Expected member:
      0002/amos_XXXX/mask_(15, X, Y, Z).npz
    """
    pat = re.compile(r"^0002/([^/]+)/mask_(\(.*\))\.npz$")
    out = {}
    shape_map = {}

    for member in zf.namelist():
        m = pat.match(member)
        if not m:
            continue

        case = m.group(1)
        shape = ast.literal_eval(m.group(2))

        if not (
            isinstance(shape, tuple)
            and len(shape) == 4
            and all(isinstance(x, int) for x in shape)
        ):
            raise RuntimeError(f"Invalid shape encoded in member: {member}")

        if case in out:
            raise RuntimeError(
                f"Multiple mask files found for {case}: "
                f"{out[case]} and {member}"
            )

        out[case] = member
        shape_map[case] = shape

    return out, shape_map


def reconstruct_ras_label(zf, member, encoded_shape):
    """
    M3D saved:
      csr_matrix(label.reshape(15, -1))

    Reconstruct directly from CSR indices so we never allocate a dense
    (15, X, Y, Z) array.
    """
    if encoded_shape[0] != 15:
        raise RuntimeError(
            f"{member}: expected 15 channels, got shape {encoded_shape}"
        )

    spatial_shape = tuple(int(x) for x in encoded_shape[1:])
    nvox = int(np.prod(spatial_shape, dtype=np.int64))

    blob = io.BytesIO(zf.read(member))
    mat = sparse.load_npz(blob).tocsr()

    if mat.shape != (15, nvox):
        raise RuntimeError(
            f"{member}: sparse matrix shape {mat.shape} does not match "
            f"encoded shape {encoded_shape}"
        )

    label_flat = np.zeros(nvox, dtype=np.uint8)
    overlap_voxels = 0
    non_binary_values = 0

    for ch in range(15):
        start = int(mat.indptr[ch])
        end = int(mat.indptr[ch + 1])

        idx = mat.indices[start:end]
        data = mat.data[start:end]

        if data.size:
            non_binary_values += int(np.count_nonzero(data != 1))

        if idx.size:
            overlap_voxels += int(np.count_nonzero(label_flat[idx] != 0))
            label_flat[idx] = ch + 1

    if non_binary_values:
        raise RuntimeError(
            f"{member}: found {non_binary_values} sparse entries that are not 1"
        )

    if overlap_voxels:
        raise RuntimeError(
            f"{member}: found {overlap_voxels} overlapping foreground voxels"
        )

    return label_flat.reshape(spatial_shape), int(mat.nnz)


def ras_to_original_voxel_orientation(label_ras, reference_img, case):
    """
    M3D data_process.py applies Orientationd(..., axcodes="RAS").
    Convert the RAS-oriented voxel array back to the target image's original
    voxel orientation.
    """
    if len(reference_img.shape) < 3:
        raise RuntimeError(f"{case}: invalid reference image shape {reference_img.shape}")

    original_shape = tuple(int(x) for x in reference_img.shape[:3])

    # This does not need to materialize the full image data.
    canonical = nib.as_closest_canonical(reference_img)
    expected_ras_shape = tuple(int(x) for x in canonical.shape[:3])

    if tuple(label_ras.shape) != expected_ras_shape:
        raise RuntimeError(
            f"{case}: M3D RAS mask shape {tuple(label_ras.shape)} != "
            f"RAS-oriented target image shape {expected_ras_shape}; "
            "refusing to guess a resampling."
        )

    original_ornt = nib.orientations.io_orientation(reference_img.affine)
    ras_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    ras_to_original = nib.orientations.ornt_transform(ras_ornt, original_ornt)

    label_original = nib.orientations.apply_orientation(
        label_ras, ras_to_original
    )

    if tuple(label_original.shape) != original_shape:
        raise RuntimeError(
            f"{case}: inverse-oriented label shape {tuple(label_original.shape)} != "
            f"original image shape {original_shape}"
        )

    return np.ascontiguousarray(label_original, dtype=np.uint8)


def reconstruct_case(zf, member_map, shape_map, case, image_path):
    if case not in member_map:
        raise RuntimeError(f"{case}: no M3D mask found in archive")

    if not image_path.is_file():
        raise FileNotFoundError(f"{case}: reference image missing: {image_path}")

    ref_img = nib.load(str(image_path))

    label_ras, nnz = reconstruct_ras_label(
        zf,
        member_map[case],
        shape_map[case],
    )

    label_original = ras_to_original_voxel_orientation(
        label_ras,
        ref_img,
        case,
    )

    unique = np.unique(label_original)
    if unique.size and (unique.min() < 0 or unique.max() > 15):
        raise RuntimeError(
            f"{case}: invalid reconstructed labels: {unique.tolist()}"
        )

    return label_original, ref_img, nnz


def verify_against_existing(
    zf,
    member_map,
    shape_map,
    images_dir,
    labels_dir,
    verify_n,
    require_exact,
):
    existing = {}
    for p in sorted(labels_dir.glob("*.nii.gz")):
        existing[nii_case_id(p)] = p

    candidates = [
        case for case in sorted(existing)
        if case in member_map and (images_dir / f"{case}.nii.gz").is_file()
    ]

    if len(candidates) < verify_n:
        raise RuntimeError(
            f"Only {len(candidates)} existing labeled cases can be cross-checked "
            f"against M3D, but --verify-n={verify_n}"
        )

    selected = candidates[:verify_n]

    print("\n=== Cross-source exact verification ===")
    print(f"Verifying {len(selected)} existing labeled cases before any writes.\n")

    all_exact = True

    for idx, case in enumerate(selected, 1):
        image_path = images_dir / f"{case}.nii.gz"
        gt_path = existing[case]

        reconstructed, _, _ = reconstruct_case(
            zf, member_map, shape_map, case, image_path
        )

        gt_img = nib.load(str(gt_path))
        gt = np.asanyarray(gt_img.dataobj)
        if gt.ndim > 3:
            gt = np.squeeze(gt)

        if tuple(gt.shape) != tuple(reconstructed.shape):
            exact = False
            mismatch = -1
            agreement = 0.0
        else:
            gt_uint = np.asarray(gt, dtype=np.uint8)
            diff = gt_uint != reconstructed
            mismatch = int(np.count_nonzero(diff))
            agreement = 1.0 - mismatch / reconstructed.size
            exact = mismatch == 0

        print(
            f"[{idx:02d}/{len(selected):02d}] {case}: "
            f"exact={exact} mismatch_voxels={mismatch} "
            f"agreement={agreement:.10f}"
        )

        all_exact = all_exact and exact

        del reconstructed, gt
        gc.collect()

    if require_exact and not all_exact:
        raise RuntimeError(
            "\nCross-source verification was NOT exact. "
            "No missing labels will be written. "
            "Do not bypass this check unless you have independently validated "
            "the spatial transform and label mapping."
        )

    print(
        "\nVerification result: "
        + ("PASS (exact voxel equality)" if all_exact else "NON-EXACT")
    )

    return all_exact


def save_label(label, ref_img, output_path):
    header = ref_img.header.copy()
    header.set_data_dtype(np.uint8)

    out = nib.Nifti1Image(
        label.astype(np.uint8, copy=False),
        ref_img.affine,
        header=header,
    )

    # Keep the reference image's qform/sform geometry where available.
    qform, qcode = ref_img.get_qform(coded=True)
    sform, scode = ref_img.get_sform(coded=True)

    if qform is not None:
        out.set_qform(qform, int(qcode))
    if sform is not None:
        out.set_sform(sform, int(scode))

    tmp = output_path.with_name(output_path.name + ".tmp.nii.gz")
    nib.save(out, str(tmp))
    tmp.replace(output_path)


def load_requested_cases(args):
    if args.cases_file:
        lines = Path(args.cases_file).read_text(encoding="utf-8").splitlines()
        cases = []
        for line in lines:
            name = line.strip()
            if not name:
                continue
            if name.endswith(".nii.gz"):
                name = name[:-7]
            cases.append(name)
        return cases

    if args.cases:
        return [
            x[:-7] if x.endswith(".nii.gz") else x
            for x in args.cases
        ]

    return list(DEFAULT_MISSING_CASES)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--m3d-zip", required=True, type=Path)
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)

    ap.add_argument("--cases-file", type=Path, default=None)
    ap.add_argument("--cases", nargs="*", default=None)

    ap.add_argument(
        "--verify-n",
        type=int,
        default=10,
        help="Number of already-labeled cases to require exact voxel equality on.",
    )

    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Only perform cross-source verification; write nothing.",
    )

    ap.add_argument(
        "--allow-nonexact-verification",
        action="store_true",
        help="Dangerous: do not require exact equality on existing labels.",
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an already-existing target label.",
    )

    args = ap.parse_args()

    for p, kind in [
        (args.m3d_zip, "M3D zip"),
        (args.images_dir, "images directory"),
        (args.labels_dir, "labels directory"),
    ]:
        if kind == "M3D zip" and not p.is_file():
            raise FileNotFoundError(f"{kind} not found: {p}")
        if kind != "M3D zip" and not p.is_dir():
            raise FileNotFoundError(f"{kind} not found: {p}")

    requested = load_requested_cases(args)

    print("M3D archive :", args.m3d_zip)
    print("Images dir  :", args.images_dir)
    print("Labels dir  :", args.labels_dir)
    print("Requested   :", ", ".join(requested))

    with zipfile.ZipFile(args.m3d_zip, "r") as zf:
        member_map, shape_map = build_mask_member_map(zf)
        print(f"M3D masks indexed: {len(member_map)}")

        missing_in_archive = [c for c in requested if c not in member_map]
        if missing_in_archive:
            raise RuntimeError(
                "Requested cases missing from M3D archive: "
                + ", ".join(missing_in_archive)
            )

        # Mandatory safety gate.
        verify_against_existing(
            zf,
            member_map,
            shape_map,
            args.images_dir,
            args.labels_dir,
            args.verify_n,
            require_exact=not args.allow_nonexact_verification,
        )

        if args.verify_only:
            print("\n--verify-only specified: no files written.")
            return 0

        print("\n=== Recovering requested missing labels ===\n")

        written = []

        for idx, case in enumerate(requested, 1):
            image_path = args.images_dir / f"{case}.nii.gz"
            output_path = args.labels_dir / f"{case}.nii.gz"

            if output_path.exists() and not args.overwrite:
                raise FileExistsError(
                    f"{case}: target already exists: {output_path}. "
                    "Use --overwrite only if intentional."
                )

            reconstructed, ref_img, nnz = reconstruct_case(
                zf,
                member_map,
                shape_map,
                case,
                image_path,
            )

            save_label(reconstructed, ref_img, output_path)

            # Re-open and verify saved geometry/data.
            check_img = nib.load(str(output_path))
            check = np.asanyarray(check_img.dataobj)

            if tuple(check.shape) != tuple(ref_img.shape[:3]):
                raise RuntimeError(
                    f"{case}: saved shape {check.shape} != image shape "
                    f"{ref_img.shape[:3]}"
                )

            if not np.allclose(check_img.affine, ref_img.affine, atol=1e-6):
                raise RuntimeError(f"{case}: saved affine differs from image affine")

            uniq = np.unique(check)
            print(
                f"[{idx:02d}/{len(requested):02d}] {case}: "
                f"saved={output_path.name} shape={check.shape} "
                f"labels={uniq.tolist()} sparse_nnz={nnz}"
            )

            written.append(output_path)

            del reconstructed, check
            gc.collect()

    print("\n========================================")
    print("Recovery complete")
    print("========================================")
    print(f"Written labels: {len(written)}")
    for p in written:
        print(" ", p)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
