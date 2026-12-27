import os
import json
import collections
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.0,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.7,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DJ_DIR = r"G:\.shortcut-targets-by-id\1ZgdRuS7tiTsS3cG-aiAegChtrl4CxJyR\GeoFiLM_Paper2\dual_judge_eval"
OUT_DIR = r"g:\My Drive\skripsimamak\IESPL\jai_geofilm_canon\figures"
os.makedirs(OUT_DIR, exist_ok=True)

df_q = pd.read_csv(os.path.join(DJ_DIR, "summary_l1_and_full_judge_qwen25_7b.csv")).set_index("Model")
df_l = pd.read_csv(os.path.join(DJ_DIR, "summary_l1_and_full_judge_llama31_8b.csv")).set_index("Model")

# Load exact unique L1 polyp_removal_status signatures
gp_q = json.load(open(os.path.join(DJ_DIR, "global_pool_l1_qwen25_7b.json"), encoding="utf-8"))
gp_l = json.load(open(os.path.join(DJ_DIR, "global_pool_l1_llama31_8b.json"), encoding="utf-8"))

counts = collections.defaultdict(lambda: {"n": 0, "q_ok": 0, "l_ok": 0})
for sig, vq in gp_q.items():
    if "polyp_removal_status" in vq:
        parts = sig.split("||")
        gold = parts[1].split(":", 1)[1] if len(parts) > 1 and ":" in parts[1] else "?"
        counts[gold]["n"] += 1
        counts[gold]["q_ok"] += int(vq["polyp_removal_status"] == 1)
        vl = gp_l.get(sig, {})
        counts[gold]["l_ok"] += int(vl.get("polyp_removal_status", 0) == 1)

# Colors (Okabe-Ito)
C_A0 = "#999999"
C_M4 = "#56B4E9"
C_B1 = "#0072B2"
C_GAU = "#D55E00"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95),
                               gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.30})

# --- Panel (a): B1 vs M4 vs A0 vs Gautam across protocols (Qwen vs Llama) ---
cats_a = ["L1\nDet.", "L1\nQwen", "L1\nLlama", "L2+L3\nQwen", "L2+L3\nLlama", "Full-J\nQwen", "Full-J\nLlama"]
x = np.arange(len(cats_a))
w = 0.19

def vals_for(m):
    return [
        df_q.loc[m, "L1_Det (%)"],
        df_q.loc[m, "L1_Judge (%)"],
        df_l.loc[m, "L1_Judge (%)"],
        df_q.loc[m, "L2+L3_Judge (%)"],
        df_l.loc[m, "L2+L3_Judge (%)"],
        df_q.loc[m, "Overall_FullJudge (%)"],
        df_l.loc[m, "Overall_FullJudge (%)"],
    ]

series = [
    ("A0 (0.236B)", "A0_VQAonly_r32", C_A0),
    ("M4 GeoFiLM (0.238B)", "M4_GeoFiLM_r32", C_M4),
    ("B1 GeoFiLM-Canon (0.238B)", "Bridge_B1_M4_CanonBridge", C_B1),
    ("Qwen2.5-VL-7B-ft (8.33B)", "Gautam_Qwen2.5VL_7B", C_GAU),
]

for k, (lbl, mkey, col) in enumerate(series):
    offset = (k - 1.5) * w
    ax1.bar(x + offset, vals_for(mkey), width=w, color=col, label=lbl,
            edgecolor="white", linewidth=0.35, zorder=3)

ax1.set_xticks(x)
ax1.set_xticklabels(cats_a)
ax1.set_ylabel("Accuracy (%)")
ax1.set_ylim(72, 97)
ax1.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.text(-0.14, 1.04, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=8.8)

# --- Panel (b): L1 polyp_removal_status unique signatures by gold label ---
gold_order = ["not relevant", "no", "yes"]
xb = np.arange(len(gold_order))
wb = 0.34
q_pct = [100.0 * counts[g]["q_ok"] / counts[g]["n"] for g in gold_order]
l_pct = [100.0 * counts[g]["l_ok"] / counts[g]["n"] for g in gold_order]
x_lbls = [f"'{g}'\n(n={counts[g]['n']})" for g in gold_order]

b_q = ax2.bar(xb - wb/2, q_pct, width=wb, color="#0072B2", label="Qwen2.5-7B-Instruct",
              edgecolor="white", linewidth=0.4, zorder=3)
b_l = ax2.bar(xb + wb/2, l_pct, width=wb, color="#E69F00", label="Llama-3.1-8B-Instruct",
              edgecolor="white", linewidth=0.4, zorder=3)

for rect, g in zip(b_q, gold_order):
    val = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width()/2, val + 1.8,
             f"{counts[g]['q_ok']}/{counts[g]['n']}", ha="center", va="bottom",
             fontsize=6.3, color="#004C77", fontweight="bold")
for rect, g in zip(b_l, gold_order):
    val = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width()/2, val + 1.8,
             f"{counts[g]['l_ok']}/{counts[g]['n']}", ha="center", va="bottom",
             fontsize=6.3, color="#8C5E00", fontweight="bold")

ax2.set_xticks(xb)
ax2.set_xticklabels(x_lbls)
ax2.set_ylabel("Judge acceptance rate (%)")
ax2.set_ylim(0, 112)
ax2.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=1, frameon=False, fontsize=6.9)
ax2.text(-0.18, 1.04, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=8.8)

# Shared legend for panel (a) above panel (a)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=2, frameon=False,
           columnspacing=0.9, handletextpad=0.4)

plt.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.19)
out_png = os.path.join(OUT_DIR, "fig4_judge_audit.png")
out_pdf = os.path.join(OUT_DIR, "fig4_judge_audit.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
print("Saved:", out_png, out_pdf)
print("Verified L1 polyp_removal_status counts:", dict(counts))
