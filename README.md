# ABP-ECCT

This repository contains the implementation and recorded experiments for **Dynamic Basis Selection and Syndrome Search for Transformer Decoding of Short Block Codes**.

The layout follows the compact research-repository style used by the official EfficientMPT release. The decoder implementation remains under `src/`, code descriptions and matrices under `data/`, released weights under `checkpoints/`, and archived observations under `results/`. The paper source and PDF are distributed separately.

## Installation

Create a Python 3.12 environment and install the pinned dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU evaluation requires a BF16-capable NVIDIA GPU, CUDA-compatible PyTorch, an OpenMP C++ compiler, and `tectonic` only when rebuilding the manuscript. The recorded runs used one RTX 4090, PyTorch 2.9.1+cu128, CUDA 12.8, NumPy 2.3.3, SciPy 1.16.3, and Matplotlib 3.10.8.

## Main commands

Compile the C++ OSD helper.

```bash
g++ -O3 -march=native -fopenmp -shared -fPIC cpp/abp_osd.cpp -o cpp/libabp_osd.so
```

Inspect available devices before a GPU run.

```bash
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
```

Rebuild the fixed PAC analysis from the archived observations.

```bash
python -m src.analyze_pac_grid
python -m src.summarize_controls
python -m src.summarize_exploratory
python -m src.plot_pac_grid
python -m src.make_paper_figures
```

Run the primary evaluators sequentially into a fresh directory.

```bash
python -m src.eval_mask_controls --output-dir replay
python -m src.eval_basis_refresh --output-dir replay
python -m src.eval_pac_replication --output-dir replay
python -m src.eval_pac_grid --output-dir replay
```

The evaluators use shared GPU locks and enforce the three-physical-GPU limit used by the project. They do not overwrite archived files.

## Training

The main training recipe is documented in `revisions/REPRODUCE.md`. The supplied checkpoints reproduce the reported frozen-model analyses. Training variation is not included in the reported bootstrap intervals.

## Reference implementation

The project structure is inspired by the official EfficientMPT repository:

<https://github.com/iil-postech/efficientmpt>

ABP-ECCT is an independent implementation and does not copy EfficientMPT source files.
