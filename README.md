# GeoFiLM-Canon

Companion code and evaluation summary artifacts for **"GeoFiLM-Canon: Query-Conditioned Geometric Modulation and Canonical Bridging for Compact Endoscopic VQA"** (*Journal of Automation and Intelligence*, Research Article).

## Overview

GeoFiLM-Canon adapts **`microsoft/Florence-2-base-ft`** (`768×768` default resolution; `237.79M` total parameters, `35.0×` smaller than `8,332.54M` `Qwen2.5-VL-7B-ft`) for unperturbed multi-aspect endoscopic VQA on **Kvasir-VQA-x1 (Track 1)** without external segmentation masks, bounding boxes, or multi-model orchestration.

Two core modules sit on top of LoRA-adapted Florence-2 (`r=32, α=64, dropout=0.05` + unfrozen `image_projection` / `image_proj_norm`):
1. **GeoFiLM (`M4`, `+1.73M` params):** combines learnable 2D Fourier positional encodings, 9D saliency-weighted geometric moments, and a rank-64 GELU foreground–background differential contrast stream via query-conditioned FiLM gates (ablated against query-blind `StaticGate`, `M3`).
2. **CanonicalBridge (`B1`, `+0.24M` params, FP32 block):** automatically selects 16 closed-set categories (88 atoms, `99.875%` train+val coverage) from the training split only, reads unmodulated raw visual tokens (`V_raw`, no query input), and re-injects semantic summaries through zero-initialized global and spatial gates (exact identity at step 0).

## Repository Structure

```text
GeoFiLM-Canon/
├── code/
│   ├── geofilm_bridge_core.py                           # Core GeoFiLM & CanonicalBridge modules
│   ├── 01_GeoFiLM_Paper2_Master_Ablation.ipynb          # Training/inference for A0, M3, M4
│   ├── 02_GeoFiLM_Dual_LLM_Judge_Evaluation.ipynb       # Dual-judge Hybrid & 100% Full-Judge eval
│   ├── 04_ReadoutProbe_Removal_Location_Diagnostic.ipynb# GroupKFold(5) linear-probe diagnosis
│   └── 05_GeoFiLM_CanonBridge.ipynb                     # Training/inference for B1 (GeoFiLM-Canon)
├── results/
│   ├── readout_probe/                                   # Linear-probe CSV outputs (Table 4)
│   └── dual_judge_eval/                                 # Summary, McNemar, 9-grid, κ, 18-cat CSVs
├── scripts/
│   ├── plot_fig3_readout_probe.py                       # Figure 3 generator (portable relative paths)
│   ├── plot_fig4_judge_audit.py                         # Figure 4 generator (portable relative paths)
│   └── plot_fig5_qualitative_visual.py                  # Figure 5 generator (requires 4 Kvasir-VQA-x1 frames)
├── LICENSE                                              # MIT License
├── requirements.txt
└── .gitignore
```

> **Note on unmodified logs:** The notebooks and summary CSVs under `code/` and `results/` are preserved verbatim from the original experimental runs for traceability. Some raw CSVs contain extra exploratory rows alongside the paper's controlled comparison (`A0`, `M3`, `M4`, `B1`, and `Qwen2.5-VL-7B-ft`). Large raw judge JSON caches (`~53 MB`), model weights/checkpoints, and dataset images are excluded from Git tracking.

## Reproducing Paper Figures

```bash
python scripts/plot_fig3_readout_probe.py
python scripts/plot_fig4_judge_audit.py
# For Figure 5, place Kvasir-VQA-x1 test frames idx_{12958,511,669,10}.jpg under figures/kvasir_cases/:
python scripts/plot_fig5_qualitative_visual.py
```

All plotting scripts write `.png` and `.pdf` outputs to `figures/` by default and accept `--out-dir` to customize the output directory.

## Key Verified Results (Kvasir-VQA-x1 Track 1, 15,955 Queries / 31,622 Aspects)

| Model | Params | Token-F1 (%) | ROUGE-L | BLEU-4 | EM (%) | Qwen Full-J (%) | Llama Full-J (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` (LoRA baseline) | 235.82M | 65.64 | 0.6272 | 0.3796 | 11.17 | 82.07 | 86.65 |
| `M3` (`StaticGate`) | 236.23M | 67.15 | 0.6424 | 0.3997 | 12.36 | 83.89 | 87.55 |
| `M4` (`GeoFiLM`) | 237.55M | 68.29 | 0.6532 | 0.4109 | 13.45 | 84.30 | 88.07 |
| **`B1` (`GeoFiLM-Canon`, Proposed)** | **237.79M** | **68.90** | **0.6598** | **0.4212** | **13.73** | **85.14** | **89.05** |
| `Qwen2.5-VL-7B-ft` (ref.) | 8,332.54M | 71.09 | 0.6849 | 0.4680 | 16.02 | 84.52 | 88.40 |

All claims are bounded to Track 1 normal frames. Efficiency metrics cover parameter counts and recorded single-GPU A100 training wall-clock time (`6.09 h` for `B1`); no physical hardware energy or inference latency profiling was conducted.

## Dataset & Environment

- **Dataset:** Publicly available [`SimulaMet/Kvasir-VQA-x1`](https://huggingface.co/datasets/SimulaMet/Kvasir-VQA-x1) (not redistributed here).
- **Training runtime:** Python + PyTorch on `1× NVIDIA A100-SXM4-80GB`, `transformers==4.49.0` (`SEED=42`).
- **Dual-judge runtime:** `Qwen/Qwen2.5-7B-Instruct` & `meta-llama/Llama-3.1-8B-Instruct`, `transformers==4.51.3`, `bfloat16`, fixed 5-shot JSON prompts (`do_sample=False`, `max_new_tokens=64`).
- Paths inside the Colab notebooks reference the authors' original Google Drive mount; update the dataset/output root variables before re-running.

## License

Released under the **MIT License** — see [LICENSE](LICENSE) for details.

## Citation

Citation details (DOI/volume/pages) will be added upon publication.
