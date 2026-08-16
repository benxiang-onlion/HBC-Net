#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# User configuration
# ============================================================

METRICS_XLSX = (
    "/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/"
    "nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/"
    "M0_full_fold0_test89_fast_t075/03_eval/"
    "M0_full_fold0_test89_fast_t075_metrics_v10_force_all_xyz_t050.xlsx"
)

OUT_DIR = os.path.join(os.path.dirname(METRICS_XLSX), "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# If you have measured HBC-Net inference time, fill it here.
# If it is not available yet, keep None.
# Example: HBC_TIME_S = 42.36
HBC_TIME_S = None

# HBC-Net result
HBC_PARAMS_M = 71.90
HBC_OUTPUT_CHANNELS = 9
HBC_OVERALL_DSC = 87.24


# ============================================================
# Baseline results from Swin SMT MICCAI 2024 Table 1
# Params, Time, and Overall DSC are hard-coded here.
# ============================================================

BASELINE_RESULTS = [
    {"Method": "UNETR",          "Params": 102.02, "Time": 35,  "OutputChannels": 118, "Overall": 70.88},
    {"Method": "SwinUNETR-S",    "Params": 18.34,  "Time": 15,  "OutputChannels": 118, "Overall": 73.90},
    {"Method": "nnFormer",       "Params": 149.30, "Time": 99,  "OutputChannels": 118, "Overall": 75.48},
    {"Method": "DiNTS",          "Params": 147.00, "Time": 150, "OutputChannels": 118, "Overall": 77.64},
    {"Method": "UNesT",          "Params": 87.30,  "Time": 45,  "OutputChannels": 118, "Overall": 77.70},
    {"Method": "3D UX-Net",      "Params": 53.00,  "Time": 74,  "OutputChannels": 118, "Overall": 82.53},
    {"Method": "SwinUNETR-B",    "Params": 72.76,  "Time": 37,  "OutputChannels": 118, "Overall": 82.81},
    {"Method": "nnU-Net",        "Params": 370.74, "Time": 300, "OutputChannels": 118, "Overall": 83.44},
    {"Method": "SwinUNETR-L",    "Params": 290.40, "Time": 145, "OutputChannels": 118, "Overall": 83.59},
    {"Method": "3D RepUX-Net",   "Params": 65.80,  "Time": 80,  "OutputChannels": 118, "Overall": 83.81},
    {"Method": "Universal Model","Params": 62.25,  "Time": 39,  "OutputChannels": 118, "Overall": 84.02},
    {"Method": "Swin SMT",       "Params": 170.78, "Time": 60,  "OutputChannels": 118, "Overall": 85.09},
]

HBC_RESULT = {
    "Method": "HBC-Net (ours)",
    "Params": HBC_PARAMS_M,
    "Time": HBC_TIME_S,
    "OutputChannels": HBC_OUTPUT_CHANNELS,
    "Overall": HBC_OVERALL_DSC,
}


# ============================================================
# Global plotting style
# ============================================================

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.9,
})


def save_figure(fig, name):
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"[Saved] {png_path}")
    print(f"[Saved] {pdf_path}")


# ============================================================
# Figure/Table 3: model complexity and output compactness table
# ============================================================

def draw_table3_model_complexity():
    rows = BASELINE_RESULTS + [HBC_RESULT]

    df = pd.DataFrame(rows)
    df = df[["Method", "Params", "OutputChannels", "Overall"]]

    cell_text = []
    for _, r in df.iterrows():
        cell_text.append([
            r["Method"],
            f"{r['Params']:.2f}",
            f"{int(r['OutputChannels'])}",
            f"{r['Overall']:.2f}",
        ])

    col_labels = ["Method", "Params (M)", "Output channels", "Overall DSC (%)"]

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.35)

    n_rows = len(df)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.8)

        if row == 0:
            cell.set_facecolor("#e9eef5")
            cell.set_text_props(weight="bold")

        if row == n_rows:
            cell.set_facecolor("#d7ebff")
            cell.set_text_props(weight="bold")

    ax.set_title(
        "Table 3. Model complexity and output compactness on TotalSegmentator-v2",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    save_figure(fig, "table3_model_complexity_output_compactness")
    plt.close(fig)


# ============================================================
# Optional Fig. 3(b)-style plot: speed-performance bubble plot
# This follows the spirit of Swin SMT Fig. 3(b).
# If HBC_TIME_S is None, HBC-Net will not be plotted in this figure.
# ============================================================

def draw_fig3b_speed_performance():
    rows = BASELINE_RESULTS.copy()

    if HBC_TIME_S is not None:
        rows.append(HBC_RESULT)
    else:
        print(
            "[Warning] HBC_TIME_S is None. "
            "HBC-Net will be omitted from speed-performance plot. "
            "Set HBC_TIME_S after timing if you want to include it."
        )

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))

    for _, r in df.iterrows():
        is_ours = r["Method"] == "HBC-Net (ours)"
        is_swin = r["Method"] == "Swin SMT"

        size = 18 + r["Params"] * 1.8

        if is_ours:
            color = "#d62728"
            edge = "#7f0000"
            zorder = 5
            alpha = 0.90
        elif is_swin:
            color = "#1f77b4"
            edge = "#0b3558"
            zorder = 4
            alpha = 0.80
        else:
            color = "#8aa6c1"
            edge = "#4c6278"
            zorder = 3
            alpha = 0.65

        ax.scatter(
            r["Time"],
            r["Overall"],
            s=size,
            color=color,
            edgecolor=edge,
            linewidth=0.9,
            alpha=alpha,
            zorder=zorder,
        )

        ax.text(
            r["Time"] + 2,
            r["Overall"] + 0.1,
            r["Method"],
            fontsize=8,
            ha="left",
            va="center",
        )

    ax.set_xlabel("Inference time (s)")
    ax.set_ylabel("Overall DSC (%)")
    ax.set_title("Speed-performance comparison on TotalSegmentator-v2", fontweight="bold")
    ax.grid(True, axis="both", linestyle="--", linewidth=0.6, alpha=0.35)

    ax.set_ylim(68, 89)
    ax.set_xlim(0, max(df["Time"].dropna()) * 1.08)

    # Bubble size legend
    for p in [50, 150, 300]:
        ax.scatter([], [], s=18 + p * 1.8, color="#8aa6c1",
                   edgecolor="#4c6278", alpha=0.6, label=f"{p}M params")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    save_figure(fig, "fig3b_speed_performance_like_swin_smt")
    plt.close(fig)


# ============================================================
# Optional Table 3 alternative: Params vs Accuracy plot
# This can be used when HBC-Net inference time is not measured yet.
# ============================================================
def draw_table3_params_accuracy_plot():
    rows = BASELINE_RESULTS + [HBC_RESULT]
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.0, 5.4))

    # 手动设置每个方法标签的偏移量 (dx, dy)
    # 单位和坐标轴一致：x 是 Params (M)，y 是 DSC (%)
    label_offsets = {
        "UNETR": (4, -0.20),
        "SwinUNETR-S": (4, 0.10),
        "nnFormer": (4, 0.05),
        "DiNTS": (4, 0.10),
        "UNesT": (4, -0.10),
        "3D UX-Net": (4, 0.15),
        "SwinUNETR-B": (4, -0.10),
        "nnU-Net": (4, 0.10),
        "SwinUNETR-L": (4, 0.10),
        "3D RepUX-Net": (4, 0.20),
        "Universal Model": (4, -0.18),
        "Swin SMT": (4, 0.18),
        "HBC-Net (ours)": (6, 0.22),
    }

    # 有些点比较密集，给它们加一条细引导线，视觉更清楚
    arrow_methods = {
        "3D UX-Net",
        "SwinUNETR-B",
        "3D RepUX-Net",
        "Universal Model",
        "HBC-Net (ours)",
    }

    for _, r in df.iterrows():
        method = r["Method"]
        x = r["Params"]
        y = r["Overall"]

        is_ours = method == "HBC-Net (ours)"

        if is_ours:
            color = "#d62728"
            edge = "#7f0000"
            zorder = 5
            alpha = 0.95
            marker = "*"
            size = 260
        else:
            color = "#8aa6c1"
            edge = "#4c6278"
            zorder = 3
            alpha = 0.72
            marker = "o"
            size = 85

        ax.scatter(
            x,
            y,
            s=size,
            color=color,
            edgecolor=edge,
            linewidth=0.9,
            alpha=alpha,
            marker=marker,
            zorder=zorder,
        )

        dx, dy = label_offsets.get(method, (4, 0.1))
        tx, ty = x + dx, y + dy

        if method in arrow_methods:
            ax.annotate(
                method,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=8.5,
                ha="left",
                va="center",
                arrowprops=dict(
                    arrowstyle="-",
                    color="#666666",
                    lw=0.7,
                    shrinkA=0,
                    shrinkB=4,
                ),
                zorder=10,
            )
        else:
            ax.text(
                tx,
                ty,
                method,
                fontsize=8.5,
                ha="left",
                va="center",
                zorder=10,
            )

    ax.set_xlabel("Params (M)")
    ax.set_ylabel("Overall DSC (%)")
    ax.set_title("Model complexity vs. segmentation accuracy", fontweight="bold")

    ax.grid(True, axis="both", linestyle="--", linewidth=0.6, alpha=0.35)

    ax.set_ylim(68, 89)
    ax.set_xlim(0, 395)

    # 让边框更像论文图
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    fig.tight_layout()
    save_figure(fig, "fig_3_model_complexity_vs_accuracy")
    plt.close(fig)


# ============================================================
# Table 4: Distribution of case-wise quantitative results
# Read M0 Excel and draw violin plot similar to Swin SMT Fig. 3(a)
# ============================================================

def choose_metric_column(df):
    candidates = [
        "mean_dice_gt_present",
        "mean_dice",
        "pooled_dice",
    ]

    for c in candidates:
        if c in df.columns:
            return c

    raise RuntimeError(
        "Cannot find Dice metric column in per_case_category sheet. "
        f"Available columns: {list(df.columns)}"
    )


def to_percent(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return values

    # If values are in [0, 1], convert to percentage.
    if np.nanmax(values) <= 1.5:
        values = values * 100.0

    return values


def draw_table4_distribution():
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
    summary_rows = []

    for cat in categories:
        vals = pd.to_numeric(
            df.loc[df["category"] == cat, metric_col],
            errors="coerce"
        ).dropna().to_numpy()

        vals = to_percent(vals)
        data.append(vals)

        if len(vals) == 0:
            summary_rows.append({
                "Category": cat,
                "N": 0,
                "Mean": np.nan,
                "Std": np.nan,
                "Median": np.nan,
                "IQR": np.nan,
                "Min": np.nan,
                "Max": np.nan,
            })
        else:
            q1, q3 = np.percentile(vals, [25, 75])
            summary_rows.append({
                "Category": cat,
                "N": len(vals),
                "Mean": np.mean(vals),
                "Std": np.std(vals, ddof=0),
                "Median": np.median(vals),
                "IQR": q3 - q1,
                "Min": np.min(vals),
                "Max": np.max(vals),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(OUT_DIR, "table4_distribution_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"[Saved] {summary_csv}")
    print(summary_df.round(2).to_string(index=False))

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
        body.set_linewidth(1.1)
        body.set_alpha(0.82)

    rng = np.random.default_rng(42)

    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue

        x_jitter = rng.normal(loc=i, scale=0.045, size=len(vals))
        ax.scatter(
            x_jitter,
            vals,
            s=13,
            color="#294761",
            alpha=0.32,
            linewidths=0,
            zorder=3,
        )

        med = np.median(vals)
        ax.plot(
            [i - 0.21, i + 0.21],
            [med, med],
            color="#ff8c1a",
            linewidth=2.3,
            solid_capstyle="butt",
            zorder=4,
        )

        # Put N under each category. This is useful because partial-body scans
        # may not contain every subgroup.
        ax.text(
            i,
            -7,
            f"N={len(vals)}",
            ha="center",
            va="top",
            fontsize=8,
            color="#555555",
            clip_on=False,
        )

    ax.set_xticks(range(1, len(categories) + 1))
    ax.set_xticklabels(categories)
    ax.set_ylabel("Dice score (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.set_axisbelow(True)

    ax.set_title(
        "Table 4. Distribution of the quantitative results of HBC-Net (M0) on TotalSegmentator-v2",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(bottom=0.20)
    save_figure(fig, "table4_hbcnet_m0_distribution")
    plt.close(fig)


def main():
    print("============================================================")
    print("Drawing HBC-Net Table 3 and Table 4 figures")
    print("============================================================")
    print("Metrics Excel:", METRICS_XLSX)
    print("Output dir:", OUT_DIR)

    draw_table3_model_complexity()
    draw_table3_params_accuracy_plot()
    draw_fig3b_speed_performance()
    draw_table4_distribution()

    print("============================================================")
    print("Done.")
    print("Generated files are saved in:")
    print(OUT_DIR)
    print("============================================================")


if __name__ == "__main__":
    main()
