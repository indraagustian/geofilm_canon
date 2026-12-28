"""Generate Figure 5 (visual qualitative comparison on four Kvasir-VQA-x1 test frames).

Because Kvasir-VQA-x1 images are not redistributed in this repository, place the four
authentic test-split frames from SimulaMet/Kvasir-VQA-x1 (split="test") at:
    figures/kvasir_cases/idx_12958.jpg
    figures/kvasir_cases/idx_511.jpg
    figures/kvasir_cases/idx_669.jpg
    figures/kvasir_cases/idx_10.jpg
or specify --img-dir pointing to those files.
"""

import argparse
import os
import sys
import textwrap
from pathlib import Path
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parent.parent

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_cases(img_dir: Path):
    return [
        {
            "tag": "(a) IDX 12958",
            "subtitle": "text_presence, polyp_size, finding_count",
            "badge": "B1 wins size & count",
            "badge_bg": "#E6F4EA",
            "badge_fg": "#137333",
            "hdr_bg": "#F1F6FA",
            "img": img_dir / "idx_12958.jpg",
            "q": "Is there any text visible, what is the size range of the polyp, and how many findings are present in the image?",
            "gt": "No text is visible, the polyp measures between 11 to 20 millimeters, and there are two distinct findings observed. [no; 11-20mm; 2]",
            "rows": [
                ("A0 (0.236B)", "\"no text is visible, the polyp measures 11 to 20 millimeters, and one finding is present\"", "(1,1,0) / (1,1,0)", False, False),
                ("M4 (0.238B)", "\"no text is visible, the polyp measures greater than 20 millimeters, and one abnormal finding is present\"", "(1,0,1) / (1,0,0)", False, False),
                ("Qwen2.5-VL (8.33B)", "\"no text is visible, the polyp measures 5 to 10 millimeters, and two distinct findings are identified\"", "(1,0,1) / (1,0,1)", False, False),
                ("B1 (0.238B, Ours)", "\"no text is visible, the polyp measures 11 to 20 millimeters, and two distinct findings are present\"", "(1,1,1) / (1,1,1)", True, True),
            ],
        },
        {
            "tag": "(b) IDX 511",
            "subtitle": "procedure_type, abnormality_location",
            "badge": "B1 wins region (A0 also correct)",
            "badge_bg": "#E6F4EA",
            "badge_fg": "#137333",
            "hdr_bg": "#F1F6FA",
            "img": img_dir / "idx_511.jpg",
            "q": "What procedure is depicted in the image and where is the abnormality located?",
            "gt": "Evidence of colonic findings with abnormality observed in central and upper-central regions. [colonoscopy; center, upper-center]",
            "rows": [
                ("A0 (0.236B)", "\"the image shows a colonoscopy with abnormality scattered across central and upper regions\"", "(1,1) / (1,1)", False, False),
                ("M4 (0.238B)", "\"the image shows a colonoscopy with abnormality scattered across central and lower regions\"", "(1,0) / (1,0)", False, False),
                ("Qwen2.5-VL (8.33B)", "\"evidence of colonic mucosa observed with abnormality noted in central region\"", "(0,0) / (1,0)", False, False),
                ("B1 (0.238B, Ours)", "\"the image shows a colonoscopy with abnormality scattered across central and upper regions\"", "(1,1) / (1,1)", True, True),
            ],
        },
        {
            "tag": "(c) IDX 669 (Failure)",
            "subtitle": "box_artifact_presence, abnormality_location, instrument_location",
            "badge": "8.33B leads fine localization",
            "badge_bg": "#FCE8E6",
            "badge_fg": "#B3261E",
            "hdr_bg": "#FDF5F3",
            "img": img_dir / "idx_669.jpg",
            "q": "Are there any green or black box artifacts present, and if so, where are they located and where is the instrument situated in the image?",
            "gt": "Green and black box artifacts are present in central and upper-center regions, with an instrument in lower-right quadrant. [yes; center/upper-center; lower-right]",
            "rows": [
                ("A0 (0.236B)", "\"no green or black box artifacts are present, and the instrument is positioned in the central and lower regions of the image\"", "(1,0,1) / (0,0,1)", False, False),
                ("M4 (0.238B)", "\"evidence of green and black box artifacts are present, and the instrument is positioned in the lower-center and lower-right regions\"", "(1,0,1) / (1,0,1)", False, False),
                ("B1 (0.238B, Ours)", "\"evidence of green and black box artifacts are present, and the instrument is positioned in the central and lower regions of the image\"", "(1,0,1) / (1,0,0)", False, False),
                ("Qwen2.5-VL (8.33B)", "\"multiple green and black box artifacts are present in central and upper regions, with an instrument visible in lower-right quadrant\"", "(1,1,1) / (1,1,1)", True, False),
            ],
        },
        {
            "tag": "(d) IDX 10 (L1 Audit)",
            "subtitle": "polyp_removal_status, polyp-free mucosa",
            "badge": "Opposing judge calibration",
            "badge_bg": "#FEF3C7",
            "badge_fg": "#92400E",
            "hdr_bg": "#FAF7EE",
            "img": img_dir / "idx_10.jpg",
            "q": "Is there evidence of remaining polyps?",
            "gt": "No evidence of residual polyps. [canonical gold: not relevant]",
            "rows": [
                ("All 4 models\n(A0/M4/B1/8.33B)", "Pool negations on this prompt: \"no polyps identified\", \"no residual polyps identified\", \"no evidence of remaining polyps\"", "(0) / (1)", True, False),
                ("113 unique\naudit prompts", "98 negations: Q 2/98 vs. L 98/98; 14 positive residual claims: Q 0/14 vs. L 8/14; 1 other: 0/1", "2/113 vs.\n106/113", False, False),
            ],
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 5 (visual qualitative examples).")
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=REPO_ROOT / "figures" / "kvasir_cases",
        help="Directory containing idx_12958.jpg, idx_511.jpg, idx_669.jpg, idx_10.jpg from SimulaMet/Kvasir-VQA-x1 test split",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "figures",
        help="Output directory for PDF/PNG figures",
    )
    args = parser.parse_args()

    cases = build_cases(args.img_dir)
    missing = [str(c["img"]) for c in cases if not c["img"].exists()]
    if missing:
        print("Missing Kvasir-VQA-x1 test frames (not redistributed in this repo):", file=sys.stderr)
        for m in missing:
            print("  -", m, file=sys.stderr)
        print("Download split='test' rows 12958, 511, 669, 10 from SimulaMet/Kvasir-VQA-x1 and pass --img-dir.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    row_heights = [2.48, 2.22, 2.82, 1.66]
    total_h = sum(row_heights) + 0.32
    fig = plt.figure(figsize=(7.35, total_h), dpi=300)

    gap = 0.013
    margin_x = 0.010
    margin_y = 0.008
    usable_h = 1.0 - 2 * margin_y - gap * (len(cases) - 1)
    norm_hs = [h / sum(row_heights) * usable_h for h in row_heights]

    y_top = 1.0 - margin_y

    for idx_c, (case, bh) in enumerate(zip(cases, norm_hs)):
        y_bot = y_top - bh
        card_h_in = bh * total_h
        pt_to_y = 100.0 / (card_h_in * 72.0)

        ax = fig.add_axes([margin_x, y_bot, 1.0 - 2 * margin_x, bh])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        card = patches.FancyBboxPatch((0.2, 0.5), 99.6, 99.0,
                                      boxstyle="round,pad=0.0,rounding_size=1.1",
                                      linewidth=0.75, edgecolor="#CBD5E1", facecolor="#FFFFFF", zorder=1)
        ax.add_patch(card)

        hdr_h = 18.0 * pt_to_y
        hdr = patches.Rectangle((0.35, 100 - hdr_h - 0.5), 99.3, hdr_h,
                                facecolor=case["hdr_bg"], edgecolor="none", zorder=2)
        ax.add_patch(hdr)
        ax.plot([0.35, 99.65], [100 - hdr_h - 0.5, 100 - hdr_h - 0.5],
                color="#E2E8F0", linewidth=0.6, zorder=3)

        hy = 100 - hdr_h / 2 - 0.5
        ax.text(1.5, hy, case["tag"], fontsize=7.9, fontweight="bold", color="#0F172A",
                va="center", ha="left", zorder=4)
        tag_x_map = {0: 15.8, 1: 13.6, 2: 20.8, 3: 20.6}
        ax.text(tag_x_map[idx_c], hy, f"({case['subtitle']})", fontsize=6.9, style="italic", color="#475569",
                va="center", ha="left", zorder=4)

        ax.text(98.5, hy, case["badge"], fontsize=6.8, fontweight="bold", color=case["badge_fg"],
                va="center", ha="right", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", facecolor=case["badge_bg"],
                          edgecolor="none"))

        img_pad_x = 0.011
        img_w_fig = 0.192
        hdr_fig = bh * (hdr_h + 1.0) / 100.0
        avail_h_fig = bh - hdr_fig - 0.012
        img_y_fig = y_bot + 0.006
        ax_img = fig.add_axes([margin_x + img_pad_x, img_y_fig, img_w_fig, avail_h_fig])
        im = Image.open(case["img"]).convert("RGB")
        ax_img.imshow(im)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.7)

        tx = 22.4
        pred_x = tx + 17.8
        sx = 98.6
        cur_y = 100 - hdr_h - 4.5 * pt_to_y

        def draw_wrapped(label, text, y_start, font_sz=6.7, wrap_chars=88, label_col="#1E293B", text_col="#334155"):
            lines = textwrap.wrap(text, width=wrap_chars)
            lh = font_sz * 1.32 * pt_to_y
            for li, ln in enumerate(lines):
                y_pos = y_start - li * lh
                if li == 0:
                    ax.text(tx, y_pos, label, fontsize=font_sz, fontweight="bold", color=label_col,
                            va="top", ha="left", zorder=4)
                ax.text(tx + 4.4, y_pos, ln, fontsize=font_sz, color=text_col, va="top", ha="left", zorder=4)
            return y_start - len(lines) * lh - 1.8 * pt_to_y

        cur_y = draw_wrapped("Q:", case["q"], cur_y, font_sz=6.7, wrap_chars=86, label_col="#0F172A", text_col="#1E293B")
        cur_y = draw_wrapped("GT:", case["gt"], cur_y, font_sz=6.7, wrap_chars=86, label_col="#0F766E", text_col="#0F172A")

        cur_y -= 1.2 * pt_to_y
        ax.plot([tx, 98.6], [cur_y, cur_y], color="#E2E8F0", linewidth=0.55, zorder=3)
        cur_y -= 2.8 * pt_to_y

        hdr_lbl_r = "Score (Q / L)" if idx_c < 3 else "Q / L"
        ax.text(tx, cur_y, "Model" if idx_c < 3 else "Scope",
                fontsize=6.4, fontweight="bold", color="#64748B", va="top", ha="left", zorder=4)
        ax.text(pred_x, cur_y, "Verbatim Normalized Prediction" if idx_c < 3 else "Audit Evidence",
                fontsize=6.4, fontweight="bold", color="#64748B", va="top", ha="left", zorder=4)
        ax.text(sx, cur_y, hdr_lbl_r, fontsize=6.4, fontweight="bold", color="#64748B", va="top", ha="right", zorder=4)
        cur_y -= 9.8 * pt_to_y

        for m_lbl, pred, score, is_win, is_ours in case["rows"]:
            wrap_w = 50 if (is_win and idx_c < 3) else 55
            pred_lines = textwrap.wrap(pred, width=wrap_w)
            lbl_lines = m_lbl.split("\n")
            sc_lines = score.split("\n")
            n_lines = max(len(pred_lines), len(lbl_lines), len(sc_lines))

            fs = 6.55
            lh = fs * 1.32 * pt_to_y
            row_h = n_lines * lh + 3.0 * pt_to_y

            if is_win:
                hi_bg = "#EDF6FD" if is_ours else ("#FEF3C7" if idx_c == 3 else "#F1F5F9")
                rect = patches.Rectangle((tx - 0.6, cur_y - row_h + 1.8 * pt_to_y),
                                         98.6 - tx + 1.2, row_h,
                                         facecolor=hi_bg, edgecolor="none", zorder=2)
                ax.add_patch(rect)

            m_col = "#005A8D" if (is_win and is_ours) else ("#0F172A" if is_win else "#334155")
            for li, ln in enumerate(lbl_lines):
                ax.text(tx, cur_y - li * lh, ln, fontsize=fs, fontweight=("bold" if is_win else "normal"),
                        color=m_col, va="top", ha="left", zorder=4)

            for li, ln in enumerate(pred_lines):
                ax.text(pred_x, cur_y - li * lh, ln, fontsize=fs,
                        fontweight=("bold" if (is_win and idx_c < 3) else "normal"),
                        color=("#0F172A" if is_win else "#334155"), va="top", ha="left", zorder=4)

            sc_col = "#137333" if (is_win and idx_c < 3) else ("#92400E" if idx_c == 3 else "#475569")
            for li, ln in enumerate(sc_lines):
                ax.text(sx, cur_y - li * lh, ln, fontsize=fs, fontweight=("bold" if is_win else "normal"),
                        color=sc_col, va="top", ha="right", zorder=4)

            cur_y -= row_h + 1.6 * pt_to_y

        y_top = y_bot - gap

    out_png = args.out_dir / "fig5_qualitative_visual.png"
    out_pdf = args.out_dir / "fig5_qualitative_visual.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    print("Saved:", out_png, out_pdf)


if __name__ == "__main__":
    main()
