#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate separate qualitative multi-view assets for selected cases.

Output style:
- One independent image per case / result type / z-axis view.
- No row labels, no panel labels, no combined layout.
- Filenames carry all information, so you can number and arrange manually.

Default cases:
    s0561, s0440
Default result types:
    GT, Our
Default z-axis views:
    az=100,145,190,235

Example:
    python qualitative_generate_individual_views.py \
      --data_dir /mnt/data \
      --out_dir /mnt/data/qualitative_individual_views \
      --cases s0561 s0440 \
      --views 100 145 190 235
"""

from __future__ import annotations

import argparse
import io
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import zoom, gaussian_filter
from skimage import measure

try:
    import nibabel as nib
except Exception as exc:
    raise SystemExit("This script requires nibabel. Install with: pip install nibabel") from exc


# -------------------------
# NIfTI loading helpers
# -------------------------
def _candidate_paths(data_dir: Path, case_id: str, kind: str) -> list[Path]:
    """Return possible paths for a prediction or GT file.

    kind='our' expects algorithm result.
    kind='gt' expects manual/GT segmentation.
    """
    if kind.lower() == "our":
        names = [
            f"{case_id}.nii.gz",
            f"{case_id}_pred.nii.gz",
            f"{case_id}_our.nii.gz",
            f"{case_id}_seg.nii.gz",
        ]
    else:
        names = [
            f"{case_id}_gt.nii.gz",
            f"{case_id}_manual.nii.gz",
            f"{case_id}_label.nii.gz",
            f"{case_id}.nii(1).gz",   # uploaded/browser style name
            f"{case_id} (1).nii.gz",
        ]
    return [data_dir / n for n in names]


def _resolve_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def load_label_nifti(path: Path) -> np.ndarray:
    """Load a label NIfTI robustly.

    nibabel refuses filenames like `s0561.nii(1).gz` because the extension is unusual.
    We copy such files to a temporary `.nii.gz` name before loading. If the gzip itself
    is truncated, loading will still fail, which correctly indicates the file needs to
    be re-uploaded or regenerated.
    """
    path = Path(path)
    tmp_dir = None
    load_path = path
    try:
        if not str(path).endswith((".nii", ".nii.gz")):
            tmp_dir = tempfile.TemporaryDirectory()
            load_path = Path(tmp_dir.name) / (path.stem.replace(".nii(1)", "") + "_tmp.nii.gz")
            shutil.copyfile(path, load_path)
        img = nib.load(str(load_path))
        try:
            img = nib.as_closest_canonical(img)
        except Exception:
            pass
        return np.asarray(img.dataobj).astype(np.int16)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


# -------------------------
# Preprocessing
# -------------------------
def crop_to_foreground(arr: np.ndarray, pad: int = 6) -> np.ndarray:
    fg = arr > 0
    if fg.sum() == 0:
        return arr
    coords = np.where(fg)
    lo = [max(0, int(c.min()) - pad) for c in coords]
    hi = [min(arr.shape[i], int(c.max()) + 1 + pad) for i, c in enumerate(coords)]
    return arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def resample_nearest(vol: np.ndarray, max_dim: int = 64) -> np.ndarray:
    shape = np.array(vol.shape, dtype=float)
    scale = min(1.0, max_dim / shape.max())
    if scale >= 0.999:
        return vol
    return zoom(vol, zoom=[scale, scale, scale], order=0)


# -------------------------
# Rendering
# -------------------------
def label_color(lab: int) -> tuple[float, float, float]:
    import matplotlib.cm as cm
    cmap_names = ["tab20", "Set3", "Paired"]
    cmap = cm.get_cmap(cmap_names[(lab // 20) % len(cmap_names)])
    rgba = cmap((lab % 20) / 19.0)
    rgb = tuple(float(x) for x in rgba[:3])
    # brighten a little for publication visibility
    return tuple(min(1.0, 0.18 + 0.82 * x) for x in rgb)


def estimate_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lens = np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
    return n / lens


def plot_mesh(ax, verts: np.ndarray, faces: np.ndarray, color, alpha: float = 0.94):
    normals = estimate_normals(verts, faces)
    light_dir = np.array([0.35, -0.40, 0.85])
    light_dir = light_dir / (np.linalg.norm(light_dir) + 1e-8)
    intensity = np.clip(normals @ light_dir, 0, 1)
    facecols = []
    for s in intensity:
        shade = 0.48 + 0.52 * float(s)
        facecols.append((color[0] * shade, color[1] * shade, color[2] * shade, alpha))
    mesh = Poly3DCollection(
        verts[faces],
        facecolors=facecols,
        edgecolor=(0, 0, 0, 0.02),
        linewidths=0.05,
    )
    ax.add_collection3d(mesh)


def render_multilabel_asset(
    label_vol: np.ndarray,
    out_png: Path,
    out_pdf: Path | None = None,
    azim: float = 100,
    elev: float = 18,
    max_dim: int = 64,
    min_voxels: int = 16,
    max_classes: int = 50,
    dpi: int = 300,
    transparent: bool = True,
):
    arr = crop_to_foreground(label_vol, pad=4)
    arr = resample_nearest(arr, max_dim=max_dim)

    labs, counts = np.unique(arr, return_counts=True)
    items = [(int(l), int(c)) for l, c in zip(labs, counts) if int(l) != 0 and int(c) >= min_voxels]
    items.sort(key=lambda x: (-x[1], x[0]))
    items = items[:max_classes]

    fig = plt.figure(figsize=(2.35, 2.35), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor((1, 1, 1, 0) if transparent else "white")

    for lab, _cnt in items:
        mask = (arr == lab)
        if mask.sum() < min_voxels:
            continue
        try:
            sm = gaussian_filter(mask.astype(np.float32), sigma=0.55)
            verts, faces, _, _ = measure.marching_cubes(sm, level=0.45)
        except Exception:
            continue
        if len(faces) == 0:
            continue
        max_faces = 2600
        if len(faces) > max_faces:
            step = int(math.ceil(len(faces) / max_faces))
            faces = faces[::step]
        plot_mesh(ax, verts, faces, color=label_color(lab), alpha=0.94)

    sx, sy, sz = arr.shape
    ax.set_xlim(0, sx)
    ax.set_ylim(0, sy)
    ax.set_zlim(0, sz)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_box_aspect((sx, sy, sz))
    except Exception:
        pass
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, transparent=transparent, bbox_inches="tight", pad_inches=0.00)
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, dpi=dpi, transparent=transparent, bbox_inches="tight", pad_inches=0.00)
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/mnt/data", help="Directory containing NIfTI files")
    parser.add_argument("--out_dir", default="/mnt/data/qualitative_individual_views", help="Output directory")
    parser.add_argument("--cases", nargs="+", default=["s0561", "s0440"], help="Case IDs to render")
    parser.add_argument("--views", nargs="+", type=float, default=[100, 145, 190, 235], help="Azimuth angles around z-axis")
    parser.add_argument("--elev", type=float, default=18.0, help="Fixed elevation")
    parser.add_argument("--max_dim", type=int, default=64, help="Max rendering dimension after downsampling")
    parser.add_argument("--max_classes", type=int, default=50, help="Maximum labels rendered")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no_pdf", action="store_true", help="Only write PNG files")
    parser.add_argument("--white_bg", action="store_true", help="Use white background instead of transparent PNG/PDF")
    parser.add_argument("--skip_gt_if_missing", action="store_true", default=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    png_dir = out_dir / "png"
    pdf_dir = out_dir / "pdf"
    png_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_pdf:
        pdf_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for case_id in args.cases:
        sources = {
            "Our": _resolve_existing(_candidate_paths(data_dir, case_id, "our")),
            "GT": _resolve_existing(_candidate_paths(data_dir, case_id, "gt")),
        }
        for result_name in ["GT", "Our"]:
            src = sources[result_name]
            if src is None:
                print(f"[Skip] {case_id} {result_name}: file not found")
                continue
            try:
                arr = load_label_nifti(src)
            except Exception as exc:
                print(f"[Skip] {case_id} {result_name}: cannot read {src}: {exc}")
                continue

            for az in args.views:
                az_tag = str(int(az)) if float(az).is_integer() else str(az).replace('.', 'p')
                base = f"{case_id}_{result_name}_az{az_tag}"
                out_png = png_dir / f"{base}.png"
                out_pdf = None if args.no_pdf else pdf_dir / f"{base}.pdf"
                render_multilabel_asset(
                    arr,
                    out_png=out_png,
                    out_pdf=out_pdf,
                    azim=az,
                    elev=args.elev,
                    max_dim=args.max_dim,
                    max_classes=args.max_classes,
                    dpi=args.dpi,
                    transparent=not args.white_bg,
                )
                print(f"[Saved] {out_png}")
                if out_pdf is not None:
                    print(f"[Saved] {out_pdf}")
                summary_rows.append((case_id, result_name, az, src, out_png, out_pdf))

    # Simple manifest for manual layout.
    manifest = out_dir / "individual_view_manifest.csv"
    with manifest.open("w", encoding="utf-8") as f:
        f.write("case_id,result,azimuth,input_file,png,pdf\n")
        for row in summary_rows:
            case_id, result_name, az, src, out_png, out_pdf = row
            f.write(f"{case_id},{result_name},{az},{src},{out_png},{out_pdf or ''}\n")
    print(f"[Saved] {manifest}")


if __name__ == "__main__":
    main()
