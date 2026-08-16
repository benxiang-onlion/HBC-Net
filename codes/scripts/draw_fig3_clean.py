cat > /code/hbcnet/codes/scripts/draw_fig3_clean_final.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs/M0_full_fold0_test89_fast_t075/03_eval/paper_figures"
os.makedirs(OUT_DIR, exist_ok=True)

BASELINE_RESULTS = [
    {"Method": "UNETR",           "Params": 102.02, "Overall": 70.88},
    {"Method": "SwinUNETR-S",     "Params": 18.34,  "Overall": 73.90},
    {"Method": "nnFormer",        "Params": 149.30, "Overall": 75.48},
    {"Method": "DiNTS",           "Params": 147.00, "Overall": 77.64},
    {"Method": "UNesT",           "Params": 87.30,  "Overall": 77.70},
    {"Method": "3D UX-Net",       "Params": 53.00,  "Overall": 82.53},
    {"Method": "SwinUNETR-B",     "Params": 72.76,  "Overall": 82.81},
    {"Method": "nnU-Net",         "Params": 370.74, "Overall": 83.44},
    {"Method": "SwinUNETR-L",     "Params": 290.40, "Overall": 83.59},
    {"Method": "3D RepUX-Net",    "Params": 65.80,  "Overall": 83.81},
    {"Method": "Universal Model", "Params": 62.25,  "Overall": 84.02},
    {"Method": "Swin SMT",        "Params": 170.78, "Overall": 85.09},
    {"Method": "HBC-Net (ours)",  "Params": 71.90,  "Overall": 87.24},
]

plt.rcParams.update({
    "figure.dpi": 220,
    "savefig.dpi": 300,
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

def save_figure(fig, name):
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    print("[Saved]", png_path)
    print("[Saved]", pdf_path)

def main():
    df = pd.DataFrame(BASELINE_RESULTS)

    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    # 直接指定标签坐标，避免自动偏移造成重叠
    label_pos = {
        "HBC-Net (ours)":  (80, 87.55),

        # 左上密集区：统一拉到左侧竖排
        "Universal Model": (18, 85.00),
        "3D RepUX-Net":    (18, 84.20),
        "SwinUNETR-B":     (18, 83.35),
        "3D UX-Net":       (18, 82.45),

        # 其他区域
        "SwinUNETR-S":     (28, 73.90),
        "UNETR":           (113, 70.88),
        "UNesT":           (93, 78.05),
        "DiNTS":           (156, 77.75),
        "nnFormer":        (158, 75.45),
        "Swin SMT":        (180, 85.25),
        "SwinUNETR-L":     (300, 83.85),
        "nnU-Net":         (355, 84.05),
    }

    arrow_methods = {
        "HBC-Net (ours)",
        "Universal Model",
        "3D RepUX-Net",
        "SwinUNETR-B",
        "3D UX-Net",
        "nnU-Net",
    }

    # 先画点
    for _, r in df.iterrows():
        method = r["Method"]
        x = r["Params"]
        y = r["Overall"]

        is_ours = method == "HBC-Net (ours)"

        if is_ours:
            color = "#d62728"
            edge = "#7f0000"
            marker = "*"
            size = 310
            alpha = 0.96
            zorder = 6
        else:
            color = "#8aa6c1"
            edge = "#4c6278"
            marker = "o"
            size = 92
            alpha = 0.78
            zorder = 4

        ax.scatter(
            x, y,
            s=size,
            color=color,
            edgecolor=edge,
            linewidth=0.9,
            alpha=alpha,
            marker=marker,
            zorder=zorder,
        )

    # 再画标签，保证标签在点上层
    for _, r in df.iterrows():
        method = r["Method"]
        x = r["Params"]
        y = r["Overall"]
        tx, ty = label_pos[method]

        is_ours = method == "HBC-Net (ours)"

        bbox = dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.88,
        )

        if method in arrow_methods:
            ax.annotate(
                method,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=8.7,
                ha="left",
                va="center",
                fontweight="bold" if is_ours else "normal",
                bbox=bbox,
                arrowprops=dict(
                    arrowstyle="-",
                    color="#5f5f5f",
                    lw=0.7,
                    shrinkA=2,
                    shrinkB=5,
                    connectionstyle="arc3,rad=0.0",
                ),
                zorder=10,
            )
        else:
            ax.text(
                tx, ty,
                method,
                fontsize=8.7,
                ha="left",
                va="center",
                bbox=bbox,
                zorder=10,
            )

    ax.set_xlabel("Params (M)")
    ax.set_ylabel("Overall DSC (%)")
    ax.set_title("Model complexity vs. segmentation accuracy", fontweight="bold", pad=8)

    ax.grid(True, axis="both", linestyle="--", linewidth=0.6, alpha=0.35)

    ax.set_ylim(68, 89)
    ax.set_xlim(0, 400)

    ax.set_yticks([70, 72.5, 75, 77.5, 80, 82.5, 85, 87.5])
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    fig.tight_layout()
    save_figure(fig, "fig_3_model_complexity_vs_accuracy_final_checked")
    plt.close(fig)

if __name__ == "__main__":
    main()
PY

chmod +x /code/hbcnet/codes/scripts/draw_fig3_clean_final.py
python /code/hbcnet/codes/scripts/draw_fig3_clean_final.py