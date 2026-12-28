import argparse
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.8,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 8.8,
    "axes.linewidth": 0.75,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 3 (readout linear-probe diagnostic).")
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "results" / "readout_probe" / "verdict_m4_ckpt.csv",
        help="Path to verdict_m4_ckpt.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "figures",
        help="Output directory for PDF/PNG figures",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    # Order by readout gap (probe_auc - gen_L1/100) descending so story reads cleanly
    df["gap_l1"] = df["probe_auc"] * 100.0 - df["gen_L1"]
    df = df.sort_values("gap_l1", ascending=True).reset_index(drop=True)

    label_map = {
        "polyp_removal_status": "polyp_removal_status\n(n=355)",
        "abnormality_location": "abnormality_location\n(n=326)",
        "polyp_size": "polyp_size\n(n=311)",
        "landmark_location": "landmark_location\n(n=214)",
        "text_presence": "text_presence\n(n=405)",
        "abnormality_color": "abnormality_color\n(n=314)",
    }
    y_labels = [label_map.get(k, k) for k in df["kategori"]]
    y = np.arange(len(df))

    # Okabe-Ito colorblind-safe palette
    c_probe1 = "#0072B2"   # blue
    c_gen_l1 = "#D55E00"   # vermilion
    c_gen_all = "#009E73"  # bluish green

    fig, ax = plt.subplots(figsize=(7.4, 4.35))

    h = 0.27
    ax.barh(y + h, df["probe_auc"] * 100.0, height=h, color=c_probe1,
            label="Linear probe AUC (C=1.0, ×100)", zorder=3, edgecolor="white", linewidth=0.5)
    ax.barh(y, df["gen_ALL"], height=h, color=c_gen_all,
            label="M4 Full-Judge, all levels (%)", zorder=3, edgecolor="white", linewidth=0.5)
    ax.barh(y - h, df["gen_L1"], height=h, color=c_gen_l1,
            label="M4 Full-Judge, L1 atomic (%)", zorder=3, edgecolor="white", linewidth=0.5)

    # Random-label control markers and C=0.01 AUC diamond markers
    ax.scatter(df["ctrl_auc"] * 100.0, y + h, marker="|", s=175, color="#111111",
               linewidths=2.0, zorder=5, label="Shuffled-label control AUC (×100)")
    ax.scatter(df["probe_auc_C001"] * 100.0, y + h, marker="D", s=30, color="#E69F00",
               edgecolor="#333333", linewidth=0.55, zorder=5, label="Linear probe AUC (C=0.01, ×100)")

    # Annotate ΔAUC on the right of probe bars (compact, no overlap)
    for i, row in df.iterrows():
        xmax = max(row["probe_auc"], row["probe_auc_C001"]) * 100.0
        ax.text(xmax + 1.2, i + h, f"Δ={row['d_auc']:.2f}", va="center", ha="left",
                fontsize=8.8, color="#004C77", fontweight="bold")
        if row["gen_L1"] < 20.0:
            ax.text(row["gen_L1"] + 1.2, i - h, f"{row['gen_L1']:.2f}%", va="center", ha="left",
                    fontsize=8.6, color="#9E4300")

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    ax.set_ylim(-0.55, len(df) - 0.45)
    ax.set_xlabel("Score (%) / ROC-AUC × 100")
    ax.set_xlim(0, 116)
    ax.axvline(50, color="#BBBBBB", linestyle=":", linewidth=0.85, zorder=1)
    ax.grid(axis="x", linestyle="--", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.44, 1.17), ncol=3, frameon=False,
              columnspacing=1.0, handletextpad=0.45)

    plt.subplots_adjust(left=0.25, right=0.98, top=0.85, bottom=0.13)
    out_png = args.out_dir / "fig3_readout_probe.png"
    out_pdf = args.out_dir / "fig3_readout_probe.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    print("Saved:", out_png, out_pdf)


if __name__ == "__main__":
    main()
