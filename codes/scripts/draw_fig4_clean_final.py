#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Path configuration
# ============================================================

METRICS_XLSX = (
    "/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/"
    "nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/"
    "M0_full_fold0_test89_fast_t075/03_eval/"
    "M0_full_fold0_test89_fast_t075_metrics_v10_force_all_xyz_t050.xlsx"
)

OUT_DIR = (
    "/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/"
    "nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/"
    "M0_full_fold0_test89_fast_t075/03_eval/paper_figures"
)

os.makedirs(OUT_DIR, exist_ok=True)

OUT_NAME = "fig_4_distribution_clean_final"

# ============================================================
# Plot style
# ============================================================

plt.rcParams.update({
    "figure.dpi": 220,
    "savefig.dpi": 300,
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def choose_metric_column(df):
    candidates = [
        "mean_dice_gt_present",
        "mean_dice",
        "pooled_dice",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise RuntimeError(
        "Cannot find Dice metric column in per_case_category sheet. "
        f"Available columns: {list(df.columns)}"
    )


def to_percent(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return values
    if np.nanmax(values) <= 1.5:
        values = values * 100.0
    return values


def save_figure(fig, name):
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")

    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)

    print("[Saved]", png_path)
    print("[Saved]", pdf_path)


def main():
    if not os.path.isfile(METRICS_XLSX):
        raise FileNotFoundError(f"Metrics Excel not found: {METRICS_XLSX}")

    xls = pd.ExcelFile(METRICS_XLSX)
    if "per_case_category" not in xls.sheet_names:
        raise RuntimeError(
            "The Excel file does not contain sheet 'per_case_category'. "
            f"Available sheets: {xls.sheet_names}"
        )

    df = pd.read_excel(METRICS_XLSX, sheet_name="per_case_category")
    metric_col = choose_metric_column(df)

    categories = ["Organs", "Vertebrae", "Muscles", "Ribs", "Vessels"]
    data = []

    for cat in categories:
        vals = pd.to_numeric(
            df.loc[df["category"] == cat, metric_col],
            errors="coerce"
        ).dropna().to_numpy()

        vals = to_percent(vals)
        data.append(vals)

    # ========================================================
    # Draw figure
    # ========================================================
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    parts = ax.violinplot(
        data,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        widths=0.78,
    )

    for body in parts["bodies"]:
        body.set_facecolor("#4c78a8")
        body.set_edgecolor("#1f3f66")
        body.set_linewidth(1.15)
        body.set_alpha(0.82)

    rng = np.random.default_rng(42)

    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue

        # Jittered case points
        x_jitter = rng.normal(loc=i, scale=0.045, size=len(vals))
        ax.scatter(
            x_jitter,
            vals,
            s=13,
            color="#294761",
            alpha=0.30,
            linewidths=0,
            zorder=3,
        )

        # Median bar
        median_value = np.median(vals)
        ax.plot(
            [i - 0.22, i + 0.22],
            [median_value, median_value],
            color="#ff8c1a",
            linewidth=2.4,
            solid_capstyle="butt",
            zorder=4,
        )

    ax.set_xticks(range(1, len(categories) + 1))
    ax.set_xticklabels(categories)
    ax.set_ylabel("Dice score (%)")

    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.set_axisbelow(True)

    # 不加 title，不加 legend，不加 N=x
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(bottom=0.13)

    save_figure(fig, OUT_NAME)
    plt.close(fig)


if __name__ == "__main__":
    main()
