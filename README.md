# Beyond Closed Vocabulary: Dynamic Open-Vocabulary Test-Time Adaptation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Backbones](https://img.shields.io/badge/Backbones-CLIP%20%7C%20OpenCLIP%20%7C%20SigLIP-purple.svg)](#multi-backbone-support)

Official PyTorch implementation of **DOV-TTA** (*Dynamic Open-Vocabulary Test-Time Adaptation*), the **DOV-Bench** four-track modular benchmark, and **SPAR** (*Subspace-Preserving Agnostic Rectification*), together with fair dynamic-vocabulary implementations of **16 representative CLIP TTA baselines through 2026**.

---

## Overview

Existing Test-Time Adaptation methods for Vision-Language Models (VLMs) implicitly assume a **static, closed candidate vocabulary** ($\mathcal{C}_1 = \dots = \mathcal{C}_T$). This assumption conceals three critical failure modes in real-world open-vocabulary deployment:

1. **Class-Bound State Lock-In**: Cache- and prototype-based adapters index states strictly by fixed class slots, failing to transfer visual domain knowledge to newly introduced concepts ($\text{FWT}_{\text{ov}} \approx 0$) while growing linearly in memory ($O(|\mathcal{V}_{\text{seen}}|)$).
2. **Open-Vocabulary Collapse**: Entropy- and information-based parameter/subspace updates induce unconstrained drift in the orthogonal complement $\mathcal{U}_t^\perp$ of the active text subspace $\mathcal{U}_t = \mathrm{span}(\mathbf{T}_t)$, silently eroding zero-shot alignment on unqueried concepts and collapsing intra-class fine-grained separability under `Coarse → Fine` switches.
3. **Closed-Query & Dynamic OOV Blindness**: Out-of-vocabulary (OOV) samples ($y_t \notin \mathcal{C}_t$) poison adaptation or are permanently discarded, preventing immediate reactivation when previously rejected concepts later enter $\mathcal{C}_{t+\Delta}$.

### What This Repository Provides

- **DOV-Bench (`dov_bench/`)**: A deterministic, zero-leakage, four-track streaming benchmark obeying a strict **causal predict-then-adapt protocol without oracle resets**:
  - **Track 1 — Cross-Vocab Domain Transfer & Preservation**: 4 disjoint WordNet slices on ImageNet-C (5 corruptions, Sev. 5), ImageNet-R, ImageNet-Sketch, and 50/50 Base→Novel fine-grained streams (FGVC-Aircraft, StanfordCars) paired with held-out `OV-Probe` collapse tracking.
  - **Track 2 — Dynamic Streaming Vocabulary**: Variable query sizes $K_t \in [10, 100]$, controlled adjacent overlap $\rho \in \{0.0, 0.3, 0.7\}$, and cross-domain concept revisitation ($\text{BWT}_{\text{ov}}$).
  - **Track 3 — Semantic Granularity & Lexical Shift**: Bidirectional `Coarse ↔ Fine` switches (CIFAR-100-C, BREEDS Living-17 / Entity-30) and 3-way lexical drift (Standard Name / WordNet Synonym / Visual Attribute descriptions on ImageNet-R & Flowers102).
  - **Track 4 — Dynamic OOV & Concept Activation**: Near-OOV (held-out sibling classes activated into $\mathcal{C}_t$ at $t \ge T/2$) and Far-OOV (corrupted DTD textures) at $\gamma \in \{20\%, 40\%\}$.
- **SPAR (`adapters/spar.py`)**: A unified $O(1)$-space framework combining:
  - **EVT-Calibrated OOV Gate & Decoupled Routing**: Vocabulary-size- and shift-invariant peak salience $\psi_t$ with dead-zone semantic gating that blocks OOV pseudo-label poisoning while preserving visual statistics.
  - **Subspace-Preserving Visual Manifold Rectification**: Lightweight visual LayerNorm adaptation via multi-view consistency ($\mathcal{L}_{\text{vis}}$), gated scale-normalized alignment ($\mathcal{L}_{\text{sem}}$), and $O(d r_t)$ orthogonal-complement pairwise cosine geometry preservation ($\mathcal{L}_{\text{geo}}$) computed via economy QR/SVD decomposition and in-place frozen weight swapping (zero duplicate backbone memory).
  - **Label-Free Continuous Visual Memory ($\mathcal{M}$)**: Fixed-capacity ($N_{\max}=512$, **1.96 MB** constant state) streaming visual density clusters for on-demand prototype synthesis via sparse cross-modal attention.
- **16 Representative Baselines (`adapters/`)**: Fairly upgraded to handle arbitrary evolving $\mathcal{C}_t$ under a unified `DynamicOVAdapter` contract.

---

## Main Benchmark Highlights

All results below are 3-seed averages on a single NVIDIA RTX 4090 GPU under strict zero-leakage calibration (`configs/spar_frozen.yaml` tuned solely on disjoint `val_calib`: ImageNet-V2 + Shot Noise & Motion Blur).

| Benchmark / Track | Key Metric | Frozen CLIP | BITTA (ICLR'26) | GOLD (CVPR'26) | MOON (ICML'26) | TALOR (NeurIPS'26) | **SPAR (Ours)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track 1 — ImageNet-C (5 Corr.)** | $\text{Acc}_{\text{on}}$ / $\text{FWT}_{\text{ov}}$ / $\Delta_{\text{col}}$ | 48.42 / 0.00 / 0.00 | 51.80 / +2.97 / -1.97 | 51.97 / +3.12 / -2.01 | 48.10 / -0.47 / 0.00 | — | **53.73 / +5.56 / -0.16** |
| **Track 1 — ImageNet-R / FG-Avg** | $\text{Acc}_{\text{on}}$ (%) | 74.58 / 54.79 | 73.75 / 52.81 | 73.75 / 51.88 | 73.75 / 54.06 | — | **76.25 / 56.25** |
| **Track 2 — Streaming Vocab** | $\rho=0.0$ / $0.3$ / $0.7$ (%) | 75.54 / 77.71 / 79.92 | 74.88 / 76.08 / 79.17 | 75.75 / 76.46 / 79.12 | 75.17 / 77.46 / 80.04 | — | **76.88 / 78.46 / 81.21** |
| **Track 3 — BREEDS Granularity** | `C→F` / `F→C` (%) | 82.67 / 46.58 | 82.50 / 51.88 | 83.42 / 56.88 | 83.96 / 49.17 | — | **89.38 / 57.12** |
| **Track 3 — Lexical Drift** | Synonym / Attribute (%) | 36.50 / 29.33 | 31.71 / 26.54 | 32.96 / 28.71 | 37.38 / 29.67 | — | **38.62 / 33.96** |
| **Track 4 — Near-OOV** | $\text{H-Score}_{\text{ov}}$ / $\text{Acc}_{\text{act}}$ (%) | 46.20 / 75.92 | 23.69 / 61.67 | — | 46.20 / 75.08 | 23.50 / 73.00 | **59.20 / 76.08** |
| **Track 4 — Far-OOV** | $\text{AUROC}$ / $\text{H-Score}$ / $\Delta_{\text{col}}$ | 93.36 / 81.26 / 0.00 | 59.16 / 27.75 / -50.88 | — | 93.36 / 81.32 / 0.00 | 51.39 / 12.32 / -3.43 | **90.79 / 80.49 / -0.18** |
| **Cross-Backbone — CLIP ViT-L/14** | T1 / T3 `C→F` / T4 H-Score | 85.94 / 88.22 / 25.84 | 87.78 / 92.33 / 10.23 | — | 86.00 / 89.11 / 25.84 | 84.94 / 89.44 / 25.20 | **88.22 / 92.89 / 48.09** |
| **Cross-Backbone — SigLIP ViT-B/16** | T1-FWT / T3 `C→F` / T4 H-Score | 0.00 / 93.56 / 0.00 | +1.41 / 93.89 / 0.00 | — | -0.07 / 94.44 / 0.00 | -34.07 / 64.89 / 12.02 | **+1.70 / 96.33 / 66.54** |
| **Scalability & Non-i.i.d.** | State Mem (`100→5k`) / Dir. ($\alpha=0.1$) | 0.00 MB / 81.22 | 0.46 MB / 82.67 | 0.52 MB / 83.61 | 0.21→9.79 MB / 81.50 | 0.56 MB / 81.17 | **1.96 MB ($O(1)$) / 84.17** |

---

## Repository Structure

```text
.
├── adapters/
│   ├── dov_base.py            # BackboneWrapper (CLIP/OpenCLIP/SigLIP) & DynamicOVAdapter ABC
│   ├── spar.py                # SPAR (Subspace-Preserving Agnostic Rectification) + ablation flags
│   ├── inference_only.py      # Frozen CLIP, ZERO (NeurIPS'24), Panda (AAAI'26)
│   ├── param_subspace.py      # TPT, TENT (V-LN), BATCLIP (ICCV'25), BITTA (ICLR'26), GOLD (CVPR'26)
│   ├── state_cache.py         # Dynamic concept-keyed TDA, StatA, ADAPT, MOON (ICML'26), PTA (arXiv'26)
│   ├── openset_ood.py         # CLIPTTA (NeurIPS'25), TTL (CVPR'26), DOCO (CVPR'26), TALOR (NeurIPS'26)
│   └── registry.py            # Unified adapter factory across all 18 methods
├── configs/
│   ├── backbones.yaml         # Model specs for CLIP-B/16, CLIP-L/14, OpenCLIP-B/16, SigLIP-B/16
│   └── spar_frozen.yaml       # Zero-leakage SPAR hyperparameters & OOV thresholds frozen on val_calib
├── dov_bench/
│   ├── loaders.py             # Unified WebDataset (.tar) & Parquet dataset loaders
│   ├── corruptions.py         # Hendrycks-style Severity-5 corruptions (val_calib & DOCO Far-OOV)
│   ├── splits_builder.py      # WordNet 4-slice, BREEDS hierarchy, CIFAR-100-C, & lexical prompt builders
│   ├── splits/                # Pre-generated deterministic split JSON files
│   ├── streams.py             # Deterministic 4-track + val_calib + OV-Probe + Dirichlet stream engine
│   └── evaluator.py           # Five-dimensional evaluator (Acc, FWT, Collapse, BWT, AUROC, H-Score, ECE, FPS, Mem)
├── runners/
│   ├── download_datasets.py   # Resumable direct dataset downloader (HuggingFace WebDataset / Parquet)
│   ├── smoke_gate1.py         # Quick smoke test on ImageNet-R 1k subset
│   ├── run_calibrate.py       # P0: Zero-leakage calibration on val_calib -> configs/spar_frozen.yaml
│   ├── run_experiments.py     # Resumable 3-seed runner for Tracks 1-4, Backbones, Ablation, Efficiency, Diagnostics
│   └── update_spar_diagnostics.py
├── scripts/
│   └── run_all.sh             # End-to-end reproduction script
├── tests/
│   ├── test_dov_bench.py      # Unit tests for zero-leakage splits, determinism, and Near-OOV activation
│   └── test_spar.py           # Unit tests for LN gradient isolation, O(1) memory, EVT gating, zero-side-effect probe
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

1. **Create a Python 3.10+ environment** (Conda or `venv`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install PyTorch** (matching your CUDA version, e.g. CUDA 11.8/12.1) and project dependencies:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   pip install -r requirements.txt
   ```

3. **Download the NLTK WordNet corpus** (used for WordNet 4-slice partitioning, BREEDS hierarchies, and lexical synonym/attribute generation):
   ```bash
   python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
   ```

---

## Dataset Preparation

By default, datasets are stored under `./data` and experiment outputs under `./results`. You can override both via environment variables:

```bash
export DOV_DATA_ROOT=/path/to/your/datasets
export DOV_RESULTS_ROOT=/path/to/your/results
# Optional: use a HuggingFace mirror if needed
# export HF_ENDPOINT=https://hf-mirror.com
```

We provide a resumable downloader (`runners/download_datasets.py`) pulling public WebDataset shards directly from `clip-benchmark`:

```bash
# Core datasets (ImageNet-V2, Caltech101, Flowers102, DTD, CIFAR-100)
python runners/download_datasets.py wave1

# Fine-grained & shift datasets (FGVC-Aircraft, StanfordCars, ImageNet-Sketch)
python runners/download_datasets.py wave2
```

For ImageNet-R, download `clip-benchmark/wds_imagenet-r` into `$DOV_DATA_ROOT/wds_imagenet-r` (with `classnames.txt` and `test/{0..3}.tar`). Expected directory layout:

```text
$DOV_DATA_ROOT/
├── wds_imagenet-r/         # classnames.txt + test/*.tar
├── wds_imagenetv2/         # classnames.txt + test/*.tar
├── wds_imagenet_sketch/    # classnames.txt + test/*.tar
├── wds_caltech101/         # classnames.txt + test/*.tar (OV-Probe)
├── wds_flowers102/         # classnames.txt + test/*.tar
├── wds_fgvc_aircraft/      # classnames.txt + test/*.tar
├── wds_cars/               # classnames.txt + test/*.tar
├── wds_cifar100/           # classnames.txt + test/*.tar
└── wds_dtd/                # classnames.txt + test/*.tar
```

---

## Quick Start & Reproducing Experiments

### 1. Run Unit Tests (No Datasets Required)
Verify DOV-Bench zero-leakage stream contracts and SPAR invariants (gradient isolation to visual LayerNorm, $O(1)$ state memory at 5,000 concepts, EVT gating, and zero-side-effect `OV-Probe` evaluation):

```bash
pytest -v tests/test_dov_bench.py tests/test_spar.py
```

### 2. Run Quick Smoke Test (ImageNet-R 1,000-image subset)
```bash
python runners/smoke_gate1.py
```

### 3. Zero-Leakage Calibration on `val_calib` (Optional — Pre-Frozen Config Included)
The repository already includes the frozen configuration in `configs/spar_frozen.yaml`. To re-run calibration strictly on disjoint `val_calib` (ImageNet-V2 + Shot Noise & Motion Blur, Severity 5):

```bash
python runners/run_calibrate.py
```

### 4. Run Full Benchmark Tracks (Automatic Resume + 3 Seeds)
Every `(track, dataset, method, seed)` result is atomically written to `$DOV_RESULTS_ROOT/<task>/` and automatically skipped if already present:

```bash
# Track 1: Cross-Vocab Domain Transfer & Open-Vocab Preservation
python runners/run_experiments.py --task track1 --seeds 0 1 2 --max_per_slice 80

# Track 2 & Track 3: Dynamic Streaming Vocab, Granularity (C<->F), & Lexical Drift
python runners/run_experiments.py --task track2_3 --seeds 0 1 2

# Track 4: Dynamic Near-OOV / Far-OOV Detection & Concept Activation
python runners/run_experiments.py --task track4 --seeds 0 1 2

# Cross-Backbone Generalization (CLIP ViT-L/14, OpenCLIP ViT-B/16, SigLIP ViT-B/16)
python runners/run_experiments.py --task backbones --seeds 0 1 2

# Component-Wise Ablation Study (8 SPAR variants)
python runners/run_experiments.py --task ablation --seeds 0 1 2

# Scalability (100 -> 5k concepts), Non-i.i.d. Dirichlet (alpha=0.1), & Diagnostic Curves
python runners/run_experiments.py --task efficiency --seeds 0 1 2
```

Or run the entire pipeline end-to-end via:
```bash
bash scripts/run_all.sh
```

---

## Supported Methods (16 Baselines + Frozen CLIP + SPAR)

| Paradigm | Methods Included (`--method` key in `adapters/registry.py`) |
| :--- | :--- |
| **Zero-Shot** | `frozen` (Frozen CLIP / OpenCLIP / SigLIP) |
| **Inference-Only** | `zero` (ZERO, NeurIPS'24), `panda` (Panda, AAAI'26) |
| **Parameter / Subspace** | `tpt` (TPT, NeurIPS'22), `tent` (TENT V-LN, ICLR'21), `batclip` (BATCLIP, ICCV'25), `bitta` (BITTA, ICLR'26), `gold` (GOLD, CVPR'26) |
| **State / Cache (Dynamic Dict)** | `tda` (TDA, CVPR'24), `stata` (StatA, CVPR'25), `adapt` (ADAPT, NeurIPS'25), `moon` (MOON, ICML'26), `pta` (PTA, arXiv'26) |
| **Open-Set / OOD TTA** | `cliptta` (CLIPTTA, NeurIPS'25), `ttl` (TTL, CVPR'26), `doco` (DOCO, CVPR'26), `talor` (TALOR, NeurIPS'26) |
| **Unified (Ours)** | **`spar`** (**SPAR: Subspace-Preserving Agnostic Rectification**) |

---

## Multi-Backbone Support

Configured in `configs/backbones.yaml` via `open_clip`:
- `clip_vit_b16`: OpenAI CLIP ViT-B/16 (`512-d`, Softmax)
- `clip_vit_l14`: OpenAI CLIP ViT-L/14 (`768-d`, Softmax)
- `openclip_vit_b16`: OpenCLIP ViT-B/16 LAION-2B (`512-d`, Softmax)
- `siglip_vit_b16`: SigLIP ViT-B/16 (`768-d`, Sigmoid)

---

## Citation

If you find **DOV-TTA**, **DOV-Bench**, or **SPAR** useful in your research, please consider citing:

```bibtex
@inproceedings{dovtta2027spar,
  title     = {Beyond Closed Vocabulary: Dynamic Open-Vocabulary Test-Time Adaptation},
  author    = {Anonymous Authors},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
