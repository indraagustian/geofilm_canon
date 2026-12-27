import os
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.6,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.9,
    "axes.linewidth": 0.75,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CSV_PATH = r"G:\.shortcut-targets-by-id\1ZgdRuS7tiTsS3cG-aiAegChtrl4CxJyR\GeoFiLM_Paper2\readout_probe\verdict_m4_ckpt.csv"
OUT_DIR = r"g:\My Drive\skripsimamak\IESPL\jai_geofilm_canon\figures"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
# Order by readout gap (probe_auc - gen_L1/100) descending so story reads cleanly
df["gap_l1"] = df["probe_auc"] * 100.0 - df["gen_L1"]
df = df.sort_values("gap_l1", ascending=True).reset_index(drop=True)

LABEL_MAP = {
    "polyp_removal_status": "polyp_removal_status\n(n=355)",
    "abnormality_location": "abnormality_location\n(n=326)",
    "polyp_size": "polyp_size\n(n=311)",
    "landmark_location": "landmark_location\n(n=214)",
    "text_presence": "text_presence\n(n=405)",
    "abnormality_color": "abnormality_color\n(n=314)",
}
y_labels = [LABEL_MAP.get(k, k) for k in df["kategori"]]
y = np.arange(len(df))

# Okabe-Ito colorblind-safe palette
C_PROBE1 = "#0072B2"   # blue
C_PROBE01 = "#56B4E9"  # sky blue
C_CTRL = "#7A7A7A"     # neutral gray
C_GEN_L1 = "#D55E00"   # vermilion
C_GEN_ALL = "#009E73"  # bluish green

fig, ax = plt.subplots(figsize=(7.2, 2.95))

h = 0.25
ax.barh(y + h, df["probe_auc"] * 100.0, height=h, color=C_PROBE1,
        label="Linear probe AUC (C=1.0, ×100)", zorder=3, edgecolor="white", linewidth=0.4)
ax.barh(y, df["gen_ALL"], height=h, color=C_GEN_ALL,
        label="M4 Full-Judge, all levels (%)", zorder=3, edgecolor="white", linewidth=0.4)
ax.barh(y - h, df["gen_L1"], height=h, color=C_GEN_L1,
        label="M4 Full-Judge, L1 atomic (%)", zorder=3, edgecolor="white", linewidth=0.4)

# Random-label control markers and C=0.01 AUC diamond markers
ax.scatter(df["ctrl_auc"] * 100.0, y + h, marker="|", s=110, color="#111111",
           linewidths=1.8, zorder=5, label="Shuffled-label control AUC (×100)")
ax.scatter(df["probe_auc_C001"] * 100.0, y + h, marker="D", s=20, color="#E69F00",
           edgecolor="#333333", linewidth=0.45, zorder=5, label="Linear probe AUC (C=0.01, ×100)")

# Annotate ΔAUC on the right of probe bars (compact, no overlap)
for i, row in df.iterrows():
    xmax = max(row["probe_auc"], row["probe_auc_C001"]) * 100.0
    ax.text(xmax + 1.2, i + h, f"Δ={row['d_auc']:.2f}", va="center", ha="left",
            fontsize=7.5, color="#004C77", fontweight="bold")
    if row["gen_L1"] < 20.0:
        ax.text(row["gen_L1"] + 1.2, i - h, f"{row['gen_L1']:.2f}%", va="center", ha="left",
                fontsize=7.3, color="#9E4300")

ax.set_yticks(y)
ax.set_yticklabels(y_labels)
ax.set_xlabel("Score (%) / ROC-AUC × 100")
ax.set_xlim(0, 116)
ax.axvline(50, color="#BBBBBB", linestyle=":", linewidth=0.85, zorder=1)
ax.grid(axis="x", linestyle="--", alpha=0.3, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(loc="upper center", bbox_to_anchor=(0.44, 1.25), ncol=3, frameon=False,
          columnspacing=1.0, handletextpad=0.45)

plt.subplots_adjust(left=0.25, right=0.98, top=0.79, bottom=0.17)
out_png = os.path.join(OUT_DIR, "fig3_readout_probe.png")
out_pdf = os.path.join(OUT_DIR, "fig3_readout_probe.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
print("Saved:", out_png, out_pdf)
