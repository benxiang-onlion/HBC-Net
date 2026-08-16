#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Render qualitative multi-view surface images for GT and Our results,
using the same label-wise surface rendering logic as the existing
`draw_fig1_hbc_surface_assets_v9_ct2dcube_pptedit.py` pipeline.

Why your previous quick renderer showed strange holes / gaps:
1) It downsampled too aggressively (e.g. max_dim ~56/64), so thin organs and thin walls became perforated.
2) It decimated faces too hard, so surfaces looked faceted and sometimes visually broken.
3) It used a simplified renderer instead of the paper-figure renderer you already tuned.
4) Transparent multi-mesh overlay + coarse meshes can expose internal gaps that are not real segmentation holes.

This script fixes that by directly reusing the same rendering strategy:
- label-wise marching cubes (NOT union-mask shell rendering)
- Gaussian-smoothed binary fields per label
- anatomical-like color mapping
- shaded Poly3DCollection meshes
- controllable downsampling / face budget

Default input directories are set to your paths:
  GT  : /code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs
  Our : /code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/
        nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/
        M0_full_fold0_test89_fast_t075/02_decode_force_all_xyz_t050/decoded_labels

Example:
python render_qualitative_surface_existing_style.py \
  --cases s0561 s0440 \
  --views 100 145 190 235 \
  --out_dir /code/hbcnet/qualitative_surface_compare \
  --max_dim 96 \
  --smooth_sigma 0.85 \
  --max_faces_per_label 12000
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import nibabel as nib
from scipy.ndimage import gaussian_filter, zoom
from skimage.measure import marching_cubes


# ============================================================
# IO helpers
# ============================================================

def load_nifti(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    try:
        img = nib.as_closest_canonical(img)
    except Exception:
        pass
    return np.asarray(img.dataobj).astype(np.int32)


def find_case_file(folder: Path, case_id: str) -> Path:
    candidates = [
        folder / f"{case_id}.nii.gz",
        folder / f"{case_id}.nii",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Cannot find case {case_id} in {folder}")


def compute_case_dice(gt: np.ndarray, pred: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean_dice_gt_present, pooled_exact_same_label_dice, foreground_pooled_dice)."""
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: GT {gt.shape}, Our {pred.shape}")
    labs = [int(x) for x in np.unique(gt) if int(x) != 0]
    dices = []
    for lab in labs:
        g = (gt == lab)
        p = (pred == lab)
        denom = int(g.sum() + p.sum())
        if denom > 0:
            dices.append(2.0 * int((g & p).sum()) / denom)
    mean_dice = float(np.mean(dices)) if dices else float("nan")
    denom_fg = int((gt > 0).sum() + (pred > 0).sum())
    fg_dice = 2.0 * int(((gt > 0) & (pred > 0)).sum()) / denom_fg if denom_fg else float("nan")
    exact_dice = 2.0 * int(((gt == pred) & (gt > 0)).sum()) / denom_fg if denom_fg else float("nan")
    return mean_dice, exact_dice, fg_dice


# ============================================================
# Basic image/volume helpers
# ============================================================

def crop_to_foreground(label: np.ndarray, pad: int = 4) -> np.ndarray:
    fg = label > 0
    if fg.sum() == 0:
        return label
    zz = np.where(fg)
    lo = [max(0, int(np.min(a)) - pad) for a in zz]
    hi = [min(label.shape[i], int(np.max(a)) + 1 + pad) for i, a in enumerate(zz)]
    return label[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def downsample_nearest(arr: np.ndarray, max_dim: int = 96) -> np.ndarray:
    shape = np.array(arr.shape, dtype=float)
    scale = min(1.0, float(max_dim) / float(shape.max()))
    if scale >= 0.999:
        return arr
    return zoom(arr, zoom=[scale, scale, scale], order=0)


def _smooth_field(field: np.ndarray, sigma: float = 0.85) -> np.ndarray:
    field = np.asarray(field, dtype=np.float32)
    if sigma <= 0:
        return field
    return gaussian_filter(field, sigma=sigma)


# ============================================================
# 3D style helpers (copied/adapted from your v9 figure renderer)
# ============================================================

def style_3d_axis(ax, shape, elev=18, azim=100):
    nx, ny, nz = shape
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_zlim(0, nz)
    try:
        ax.set_box_aspect((nx, ny, nz))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_proj_type("persp")
    except Exception:
        pass
    ax.set_axis_off()
    ax.grid(False)
    try:
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
    except Exception:
        pass


def draw_wire_cube(ax, shape, color="#4f6f91", lw=0.82, alpha=0.58,
                   grid=True, grid_steps=3, grid_alpha=0.09, grid_lw=0.32, linestyle=":"):
    nx, ny, nz = shape
    corners = np.array([
        [0, 0, 0], [nx, 0, 0], [nx, ny, 0], [0, ny, 0],
        [0, 0, nz], [nx, 0, nz], [nx, ny, nz], [0, ny, nz],
    ], dtype=float)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        ax.plot([corners[i, 0], corners[j, 0]],
                [corners[i, 1], corners[j, 1]],
                [corners[i, 2], corners[j, 2]],
                color=color, lw=lw, alpha=alpha)
    if not grid:
        return
    xs = np.linspace(0, nx, grid_steps + 1)[1:-1]
    ys = np.linspace(0, ny, grid_steps + 1)[1:-1]
    zs = np.linspace(0, nz, grid_steps + 1)[1:-1]
    for x in xs:
        ax.plot([x, x], [0, 0], [0, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([x, x], [ny, ny], [0, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([x, x], [0, ny], [0, 0], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([x, x], [0, ny], [nz, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
    for y in ys:
        ax.plot([0, nx], [y, y], [0, 0], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([0, nx], [y, y], [nz, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([0, 0], [y, y], [0, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([nx, nx], [y, y], [0, nz], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
    for z in zs:
        ax.plot([0, nx], [0, 0], [z, z], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([0, nx], [ny, ny], [z, z], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([0, 0], [0, ny], [z, z], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)
        ax.plot([nx, nx], [0, ny], [z, z], color=color, lw=grid_lw, alpha=grid_alpha, linestyle=linestyle)


def draw_box_faces(ax, shape, style="light"):
    nx, ny, nz = shape
    if style == "dark":
        face_rgba = (0.015, 0.015, 0.015, 0.30)
        edge_rgba = (0.45, 0.45, 0.45, 0.25)
    else:
        face_rgba = (0.90, 0.96, 1.0, 0.035)
        edge_rgba = (0.40, 0.57, 0.73, 0.13)
    faces = [
        [(0, 0, 0), (nx, 0, 0), (nx, ny, 0), (0, ny, 0)],
        [(0, 0, nz), (nx, 0, nz), (nx, ny, nz), (0, ny, nz)],
        [(0, 0, 0), (0, ny, 0), (0, ny, nz), (0, 0, nz)],
        [(nx, 0, 0), (nx, ny, 0), (nx, ny, nz), (nx, 0, nz)],
        [(0, 0, 0), (nx, 0, 0), (nx, 0, nz), (0, 0, nz)],
        [(0, ny, 0), (nx, ny, 0), (nx, ny, nz), (0, ny, nz)],
    ]
    pc = Poly3DCollection(faces, facecolors=[face_rgba] * len(faces),
                          edgecolors=[edge_rgba] * len(faces), linewidths=0.35)
    ax.add_collection3d(pc)


# ============================================================
# Surface shading helpers (copied/adapted from your v9 renderer)
# ============================================================

def _face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = verts[faces]
    v1 = tri[:, 1] - tri[:, 0]
    v2 = tri[:, 2] - tri[:, 0]
    n = np.cross(v1, v2)
    lens = np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
    return n / lens


def _laplacian_smooth_vertices(verts: np.ndarray, faces: np.ndarray, iterations: int = 0, lam: float = 0.25) -> np.ndarray:
    if iterations <= 0 or len(verts) == 0 or len(faces) == 0:
        return verts
    neighbours = [[] for _ in range(len(verts))]
    for tri in faces:
        a, b, c = [int(x) for x in tri]
        neighbours[a].extend([b, c])
        neighbours[b].extend([a, c])
        neighbours[c].extend([a, b])
    out = verts.astype(np.float32, copy=True)
    for _ in range(iterations):
        nxt = out.copy()
        for i, nb in enumerate(neighbours):
            if nb:
                avg = out[np.asarray(nb, dtype=np.int64)].mean(axis=0)
                nxt[i] = (1 - lam) * out[i] + lam * avg
        out = nxt
    return out


def _shaded_facecolors(verts: np.ndarray, faces: np.ndarray, base_rgb, alpha: float = 0.92,
                       ambient: float = 0.45, light_azdeg: float = 315, light_altdeg: float = 50,
                       specular: float = 0.22) -> np.ndarray:
    normals = _face_normals(verts, faces)
    az = np.deg2rad(light_azdeg)
    alt = np.deg2rad(light_altdeg)
    light_dir = np.array([
        np.cos(alt) * np.cos(az),
        np.cos(alt) * np.sin(az),
        np.sin(alt)
    ], dtype=np.float32)
    rim_dir = np.array([-0.25, 0.20, 0.95], dtype=np.float32)
    rim_dir = rim_dir / (np.linalg.norm(rim_dir) + 1e-8)
    diffuse = np.maximum(0.0, np.abs(normals @ light_dir))
    rim = np.maximum(0.0, np.abs(normals @ rim_dir))
    shiny = diffuse ** 18
    inten = ambient + 0.48 * diffuse + 0.14 * rim
    base = np.array(base_rgb, dtype=np.float32).reshape(1, 3)
    rgb = np.clip(base * inten[:, None] + specular * shiny[:, None], 0, 1)
    fc = np.concatenate([rgb, np.full((rgb.shape[0], 1), alpha, dtype=np.float32)], axis=1)
    return fc


def _plot_shaded_surface(ax, verts: np.ndarray, faces: np.ndarray, color, alpha: float = 0.92,
                         edge_alpha: float = 0.006, ambient: float = 0.45,
                         max_faces: int | None = None, mesh_smooth_iters: int = 0):
    if max_faces is not None and max_faces > 0 and len(faces) > max_faces:
        idx = np.linspace(0, len(faces) - 1, max_faces).astype(np.int64)
        faces = faces[idx]
    if mesh_smooth_iters > 0:
        verts = _laplacian_smooth_vertices(verts, faces, iterations=mesh_smooth_iters)
    facecolors = _shaded_facecolors(verts, faces, color, alpha=alpha, ambient=ambient)
    mesh = Poly3DCollection(verts[faces],
                            facecolors=facecolors,
                            edgecolors=(0, 0, 0, edge_alpha),
                            linewidths=0.03)
    try:
        mesh.set_zsort('average')
    except Exception:
        pass
    ax.add_collection3d(mesh)


# ============================================================
# Anatomical-ish colors from your figure renderer
# ============================================================

def anatomical_color_for_name(name: str, fallback):
    txt = str(name or "").lower()
    rules = [
        (["rib", "vertebra", "spine", "pelvis", "bone", "sacrum", "femur", "clavicle", "sternum"], "#d8c7a8"),
        (["lung"], "#eda5ad"),
        (["heart", "myocard", "atrium", "ventricle"], "#c83d32"),
        (["liver"], "#c86a2f"),
        (["stomach"], "#e5c85f"),
        (["intestin", "bowel", "colon", "duodenum", "jejunum", "ileum", "rectum"], "#c777c8"),
        (["spleen"], "#8a5b89"),
        (["kidney", "renal"], "#9b6a4a"),
        (["pancreas"], "#f0b36a"),
        (["aorta", "artery", "arterial"], "#d3352f"),
        (["vein", "vena", "venous", "portal"], "#2f67b2"),
        (["bladder"], "#76c779"),
        (["gallbladder"], "#6dbb5d"),
        (["esophagus", "trachea"], "#e6a88a"),
    ]
    for keys, col in rules:
        if any(k in txt for k in keys):
            return matplotlib.colors.to_rgb(col)
    return fallback


def anatomical_alpha_for_name(name: str, default: float = 0.94):
    txt = str(name or "").lower()
    if any(k in txt for k in ["rib", "verte", "spine", "sacrum", "pelvis", "femur", "bone", "skull", "humerus"]):
        return 0.34
    if "lung" in txt:
        return 0.78
    if any(k in txt for k in ["aorta", "artery", "vein", "vena", "portal", "vessel"]):
        return 0.80
    if any(k in txt for k in ["bowel", "intestin", "colon", "stomach", "liver", "spleen", "kidney", "pancreas", "heart"]):
        return 0.95
    return default


def _label_colors(label_ids: Iterable[int], label_names: Dict[int, str] | None = None) -> Dict[int, Tuple[float, float, float]]:
    """Return stable colors keyed by anatomical label ID.

    Important:
    The previous qualitative script assigned fallback colors by render order.
    Because render order is sorted by voxel size, GT and Our can assign different colors
    to the same label when organ sizes differ. That creates a false visual impression
    of label swapping/misalignment. Here the fallback color depends on label ID only,
    so the same label has the same color in GT and Our.
    """
    palette = [
        "#c86a2f", "#eda5ad", "#c83d32", "#e5c85f", "#c777c8", "#d8c7a8",
        "#2f67b2", "#d3352f", "#76c779", "#9b6a4a", "#8a5b89", "#f0b36a",
        "#5aa9e6", "#b8a1d9", "#8fbc8f", "#d6a4a4", "#7f6a93", "#a0c55f"
    ]
    out = {}
    label_names = label_names or {}
    for lab in label_ids:
        lab = int(lab)
        fallback = matplotlib.colors.to_rgb(palette[(lab - 1) % len(palette)])
        out[lab] = anatomical_color_for_name(label_names.get(lab, ""), fallback)
    return out


# ============================================================
# Core label-wise rendering (same logic as your existing code)
# ============================================================

def _sorted_label_sizes(label_small: np.ndarray, min_voxels: int = 8, max_classes: int = 117):
    label_ids = [int(x) for x in np.unique(label_small) if int(x) != 0]
    sizes = [(lab, int((label_small == lab).sum())) for lab in label_ids]
    sizes = [(lab, n) for lab, n in sizes if n >= min_voxels]
    sizes.sort(key=lambda x: x[1], reverse=True)
    return sizes[:max_classes]


def _render_label_surfaces(ax, label_small: np.ndarray, sizes, colors, alpha: float = 0.94,
                           smooth_sigma: float = 0.85, max_faces_per_label: int = 12000,
                           mesh_smooth_iters: int = 1, level: float = 0.45,
                           label_names: Dict[int, str] | None = None):
    label_names = label_names or {}
    for lab, _ in sizes:
        field = _smooth_field((label_small == lab).astype(np.float32), sigma=smooth_sigma)
        if field.max() <= level:
            continue
        try:
            verts, faces, _, _ = marching_cubes(field, level=level)
        except Exception:
            continue
        this_alpha = anatomical_alpha_for_name(label_names.get(int(lab), ""), default=alpha)
        _plot_shaded_surface(ax, verts, faces, color=colors[int(lab)], alpha=this_alpha,
                             edge_alpha=0.003, ambient=0.47,
                             max_faces=max_faces_per_label,
                             mesh_smooth_iters=mesh_smooth_iters)


def render_multilabel_surface(label: np.ndarray,
                              out_path: Path,
                              title: str = "",
                              max_dim: int = 96,
                              min_voxels: int = 8,
                              max_classes: int = 117,
                              smooth_sigma: float = 0.85,
                              alpha: float = 0.94,
                              elev: float = 18,
                              azim: float = 100,
                              box_style: str = "light",
                              label_names: Dict[int, str] | None = None,
                              max_faces_per_label: int = 12000,
                              mesh_smooth_iters: int = 1,
                              dpi: int = 300,
                              transparent: bool = True):
    label = crop_to_foreground(label, pad=4)
    label_small = downsample_nearest(label.astype(np.int32), max_dim=max_dim).astype(np.int32)
    shape = label_small.shape

    fig = plt.figure(figsize=(2.8, 2.8), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    style_3d_axis(ax, shape, elev=elev, azim=azim)
    draw_box_faces(ax, shape, style=box_style)

    sizes = _sorted_label_sizes(label_small, min_voxels=min_voxels, max_classes=max_classes)
    colors = _label_colors([lab for lab, _ in sizes], label_names=label_names)
    _render_label_surfaces(ax, label_small, sizes, colors,
                           alpha=alpha,
                           smooth_sigma=smooth_sigma,
                           max_faces_per_label=max_faces_per_label,
                           mesh_smooth_iters=mesh_smooth_iters,
                           label_names=label_names)

    edge_col = "#4f6f91" if box_style == "light" else "#8c8c8c"
    draw_wire_cube(ax, shape, color=edge_col, lw=0.82, alpha=0.58,
                   grid=True, grid_steps=3,
                   grid_alpha=0.09 if box_style == "light" else 0.20,
                   grid_lw=0.32, linestyle=":")
    if title:
        ax.set_title(title, fontsize=9, fontweight="bold", pad=0)

    fig.subplots_adjust(0, 0, 1, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, transparent=transparent, bbox_inches="tight", pad_inches=0.00)
    plt.close(fig)


# ============================================================
# Optional label names from simple csv/json tables
# ============================================================

def load_label_names(path: str | None) -> Dict[int, str]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        print(f"[Warning] label metadata not found: {p}")
        return {}
    names: Dict[int, str] = {}
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = [c.lower() for c in reader.fieldnames or []]
            # heuristic column lookup
            id_col = None
            name_col = None
            for c in reader.fieldnames or []:
                lc = c.lower()
                if id_col is None and lc in {"id", "label", "label_id", "class_id"}:
                    id_col = c
                if name_col is None and lc in {"name", "label_name", "class_name", "structure"}:
                    name_col = c
            if id_col is None or name_col is None:
                print(f"[Warning] Could not infer id/name columns from {p}")
                return {}
            for row in reader:
                try:
                    names[int(row[id_col])] = str(row[name_col])
                except Exception:
                    continue
    else:
        print(f"[Warning] Unsupported metadata format: {p}. Only CSV is supported in this standalone script.")
    return names


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", default="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs")
    parser.add_argument("--our_dir", default="/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/M0_full_fold0_test89_fast_t075/02_decode_force_all_xyz_t050/decoded_labels")
    parser.add_argument("--out_dir", default="./qualitative_surface_render_outputs")
    parser.add_argument("--cases", nargs="+", required=True, help="Case IDs, e.g. s0561 s0440")
    parser.add_argument("--views", nargs="+", type=float, default=[100, 145, 190, 235], help="Azimuths around z-axis")
    parser.add_argument("--elev", type=float, default=18.0)
    parser.add_argument("--max_dim", type=int, default=96,
                        help="Higher values reduce fake holes but are slower. Recommended 88~120.")
    parser.add_argument("--min_voxels", type=int, default=8)
    parser.add_argument("--max_classes", type=int, default=117)
    parser.add_argument("--smooth_sigma", type=float, default=0.85)
    parser.add_argument("--alpha", type=float, default=0.94)
    parser.add_argument("--max_faces_per_label", type=int, default=12000)
    parser.add_argument("--mesh_smooth_iters", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--white_bg", action="store_true", help="Use white background instead of transparent")
    parser.add_argument("--box_style", choices=["light", "dark"], default="light")
    parser.add_argument("--label_csv", default=None,
                        help="Optional CSV with columns like label_id,name for anatomical color/name rules")
    parser.add_argument("--check_dice", action="store_true",
                        help="Print quick Dice sanity checks before rendering.")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    our_dir = Path(args.our_dir)
    out_dir = Path(args.out_dir)
    label_names = load_label_names(args.label_csv)

    manifest = []
    for case_id in args.cases:
        gt_path = find_case_file(gt_dir, case_id)
        our_path = find_case_file(our_dir, case_id)
        print(f"[Load] GT  : {gt_path}")
        print(f"[Load] Our : {our_path}")
        gt = load_nifti(gt_path)
        our = load_nifti(our_path)
        if args.check_dice:
            md, exact_pd, fg_pd = compute_case_dice(gt, our)
            print(f"[Dice check] {case_id}: mean_dice_gt_present={md:.6f}, exact_same_label_pooled_dice={exact_pd:.6f}, foreground_pooled_dice={fg_pd:.6f}")

        for tag, arr in [("GT", gt), ("Our", our)]:
            for az in args.views:
                az_tag = str(int(az)) if float(az).is_integer() else str(az).replace('.', 'p')
                out_png = out_dir / "png" / f"{case_id}_{tag}_az{az_tag}.png"
                render_multilabel_surface(
                    arr,
                    out_path=out_png,
                    title="",
                    max_dim=args.max_dim,
                    min_voxels=args.min_voxels,
                    max_classes=args.max_classes,
                    smooth_sigma=args.smooth_sigma,
                    alpha=args.alpha,
                    elev=args.elev,
                    azim=az,
                    box_style=args.box_style,
                    label_names=label_names,
                    max_faces_per_label=args.max_faces_per_label,
                    mesh_smooth_iters=args.mesh_smooth_iters,
                    dpi=args.dpi,
                    transparent=not args.white_bg,
                )
                print(f"[Saved] {out_png}")
                manifest.append((case_id, tag, az, str(out_png), str(gt_path if tag == 'GT' else our_path)))

    out_csv = out_dir / "manifest.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "result", "azimuth", "png", "input_file"])
        w.writerows(manifest)
    print(f"[Saved] {out_csv}")
    print("Done.")


if __name__ == "__main__":
    main()
