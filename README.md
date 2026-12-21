# Circular Predictive Coding Unlocks Effective Depth

Closing a shallow feedforward predictive coding network into a loop turns relaxation time into effective depth; the model is trained with equilibrium propagation (EP), and every weight update is local.

[![arXiv](https://img.shields.io/badge/arXiv-2611.27610-B31B1B)](https://arxiv.org/abs/2611.27610)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/built%20with-JAX-A142F4)](https://github.com/jax-ml/jax)

Code for the paper [*Circular Predictive Coding Unlocks Effective Depth*](https://arxiv.org/abs/2611.27610) by Tommaso Salvatori and Matteo Forasassi (Relational Intelligence, Inc. and TU Wien). Every model trains either with the reference JAX code or with a fast CUDA engine that runs the same algorithm and recipe (see [Fast engines](#fast-engines)).

Take a feedforward predictive coding network and identify its first and last hidden layers, $x_0 \equiv x_L$, so that the layers form a loop. The relaxation of the value nodes then sweeps around the loop instead of stopping at the output, so the effective depth of the network is set by the relaxation time rather than by the number of layers. The free equilibrium of the loop is the fixed point of an equivalent deep equilibrium model (Theorem 1). Learning has three phases:

1. **Free phase.** Inference relaxes the value nodes to the zero-energy equilibrium $x^*$.
2. **Nudged phase.** The output is weakly pulled towards the label with strength $\beta$, and the network settles at a nearby equilibrium $x^\beta$. The computer vision model runs one nudged phase per training step, with a random sign of $\beta$; the Sudoku models run a $+\beta$ and a $-\beta$ phase and average the two updates.
3. **Local weight update.** $\Delta\theta = -\frac{\eta}{\beta}\frac{\partial E}{\partial\theta}(\theta, x^{\beta})$, with $\beta$ signed. Prediction errors vanish at $x^*$, so the free-phase term drops out, and each weight is updated from the prediction error of the node it projects to and the activity of the node it reads from.

EP approximates the implicit gradient of the equivalent deep equilibrium model (Theorem 2).

## Results

Mean ± s.d. over independent training runs. Computer vision: best top-1 accuracy over epochs (%), on the test set for CIFAR-10 and CIFAR-100 and on the 50,000-image validation set for ImageNet32. Sudoku: board accuracy (%) on the 18,000 test boards of Sudoku-hard.

### Computer vision

A circular convolutional model with a value node after every layer, encoder included, so every weight is updated from the prediction error of the node it projects to.

| Dataset | Accuracy | Command |
|---|---|---|
| CIFAR-10 | 93.54 ± 0.11 | `python -m vision.train --dataset cifar10` |
| CIFAR-100 | 72.38 ± 0.32 | `python -m vision.train --dataset cifar100` |
| ImageNet32 | 39.31 ± 0.24 | `python -m vision.train --dataset imagenet32` |

### Sudoku

- **Standard:** a circular MLP-Mixer with 1.1M parameters, read out after 300 sweeps.
- **Recursive:** a circular MLP-Mixer with 105k parameters, re-run for 32 stages, each starting from the previous stage's answer, and trained with deep supervision.

Views are digit relabelings of the same board; among 64 views, the answer with the lowest self-cost (the model's own readout cost, no labels) is selected.

| Model | One view | 64 views |
|---|---|---|
| Standard | 66.4 ± 3.4 | 90.1 ± 1.1 |
| Recursive | 84.4 ± 4.2 | 98.2 ± 0.7 |

## Fast engines

`--engine fast` trains with a CUDA engine instead of the JAX reference (`--engine jax`, the default). The fast engine keeps the recipe, the hyperparameters, the data stream and the evaluation, and changes only the arithmetic: hand-written CUDA kernels with cuBLASLt (Sudoku models) or Triton and cuDNN (computer vision), with reduced-precision storage where it does not change the training curve. Checkpoints have the same format, so every evaluation command below works on both.

```bash
python -m sudoku.train --engine fast
python -m recursive.train --engine fast
python -m vision.train --dataset cifar10 --engine fast
```

Single runs, seed 0, on one H100. Accuracy (%) as in [Results](#results): best top-1 for computer vision, single-view test board accuracy for Sudoku. Training time per epoch excludes evaluation.

| Model | Paper (mean ± s.d.) | JAX, seed 0 | Fast, seed 0 | JAX s/epoch | Fast s/epoch |
|---|---|---|---|---|---|
| CIFAR-10 | 93.54 ± 0.11 | not rerun | 93.82 | 23.8 | 10.7 |
| CIFAR-100 | 72.38 ± 0.32 | not rerun | 72.46 | 15.9 | 6.56 |
| ImageNet32 | 39.31 ± 0.24 | not rerun | 39.33 | 374.6 (first epoch) | 181.5 |
| Sudoku, standard (300 sweeps) | 66.4 ± 3.4 | 68.23 | 68.46 | 7.36 | 1.84 |
| Sudoku, recursive (32 stages) | 84.4 ± 4.2 | not rerun | 86.77 | 277.5 | about 73 |

Computer vision times are medians over epochs; the JAX ImageNet32 reference has a single epoch, which includes compilation, so its speedup comes from the first epochs (374.6 s against 192.0 s) and a steady-state benchmark (35.35 against 18.71 ms per step). The fast engines train 2.2× (CIFAR-10), 2.4× (CIFAR-100), about 1.9× (ImageNet32), 4.0× (standard Sudoku) and 3.8× (recursive Sudoku) faster per epoch. With the fast engine, evaluation included, a full CIFAR-100 run takes 23.5 min and a full ImageNet32 run 2.7 h.

The standard model ran both engines with the same seed. Both peak at epoch 120–121 (validation 0.699 fast, 0.710 JAX) and then decline, and the checkpoint selected on validation avoids the decline. Up to the peak the two validation curves stay within 0.08 board accuracy of each other; during the decline they wander apart by up to 0.37. A full run takes 20 min with the fast engine against 45 min with JAX, validation included. The recursive fast run takes 2.2 h including validation, against about 7 h for JAX (277.5 s/epoch measured on the same GPU; the full JAX run was not repeated). The recursive engine keeps FP32 copies of its state by default; `REC_FAST_FP32_MASTER=0` switches to FP16/BF16 storage, which is faster but drifts further from the JAX gradient.

The Sudoku engines compile their CUDA source with `nvcc` (sm_90a, so Hopper GPUs) on first use and cache the library in `build/fast` (`CEF_BUILD_DIR` moves it, `NVCC` picks the compiler). All fast engines need the CUDA build of PyTorch (with Triton); they were tested with PyTorch 2.7.1+cu126, Triton 3.3.1 and CUDA 12.9.

## Installation

Python 3.11+ (tested with 3.12). The models are written in JAX. On a machine with an NVIDIA GPU, install the CUDA build of JAX first, then the remaining requirements:

```bash
git clone https://github.com/rel-int/CircularEP.git
cd CircularEP
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -U "jax[cuda12]==0.4.38"   # NVIDIA GPU only; skip on CPU-only machines
pip install -r requirements.txt
```

On a CPU-only machine, `pip install -r requirements.txt` installs the CPU build of JAX, which is enough for the smoke test. `torch` and `torchvision` are only used to download CIFAR-10.

## Data

All data lives under `data/` by default:

- **CIFAR-10 and CIFAR-100** are downloaded automatically into `data/cifar` on first use.
- **ImageNet32:** `python -m vision.imagenet32.prepare` downloads the dataset and builds the arrays in `data/imagenet32`.
- **Sudoku-hard** (Palm et al., 2018; 180,000 training, 18,000 validation and 18,000 test boards): `python -m sudoku.prepare` downloads and converts the dataset into `data/sudoku`.

Every script accepts `--data_dir`; the environment variables `IMAGENET32_ROOT` and `SUDOKU_RRN_DIR` change the ImageNet32 and Sudoku locations.

## Quick start

Run everything from the repository root. Outputs are written to `runs/`, in a folder named after the run's `--seed` (default 0).

```bash
# Computer vision (writes runs/vision/<dataset>/s0/)
python -m vision.train --dataset cifar10
python -m vision.train --dataset cifar100
python -m vision.imagenet32.prepare            # once
python -m vision.train --dataset imagenet32

# Sudoku data, once
python -m sudoku.prepare

# Standard Sudoku model: train, then evaluate with one view and 64 views
python -m sudoku.train                          # writes runs/sudoku/s0/
python -m sudoku.evaluate --ckpt runs/sudoku/s0/best_eq.pkl --views 64

# Recursive Sudoku model: train, then evaluate at 32 stages with one view and 64 views
python -m recursive.train                       # writes runs/recursive/s0/
python -m recursive.evaluate --ckpt runs/recursive/s0/best.pkl
python -m recursive.evaluate --ckpt runs/recursive/s0/best.pkl --views 64
```

## Smoke test

A short end-to-end check of every training and evaluation script on tiny settings (it needs CIFAR-10, downloaded automatically, and the Sudoku data from `python -m sudoku.prepare`):

```bash
python -m vision.train --dataset cifar10 --smoke --out runs/smoke/vision
python -m sudoku.train --epochs 1 --bs 4 --max_steps 2 --n_valid 8 --out runs/smoke/sudoku
python -m sudoku.evaluate --ckpt runs/smoke/sudoku/best_eq.pkl --views 2 --n 16
python -m recursive.train --out runs/smoke/recursive --set epochs=1 ep_size=16 bs=8 n_valid=16
python -m recursive.evaluate --ckpt runs/smoke/recursive/best.pkl --stages 4 --n 16
```

## Repository layout

- `core/`: the EP engine: free and nudged phases, fixed-point solvers, spectral diagnostics and training utilities.
- `fast/`: the shared `nvcc` build helper of the CUDA engines.
- `vision/`: the circular convolutional model, CIFAR data loading, the CIFAR recipe (`recipes.py`), the training script of every computer vision result (`train.py`) and its fast engine (`fast.py`).
- `vision/imagenet32/`: ImageNet32 download and cache (`prepare.py`), loader and recipe (`recipe.py`).
- `sudoku/`: the standard Sudoku model, data preparation, training (`train.py`), its fast engine (`fast.py`) and evaluation with digit-relabeling views (`evaluate.py`).
- `recursive/`: the recursive Sudoku model, its training pipeline (`pipeline.py`, `train.py`), its fast engine (`fast.py`, `fast.cu`) and evaluation (`evaluate.py`).
- `sudoku/tools/`, `recursive/tools/`: checks of a fast engine against the JAX gradient, and timing.
- `paper/`: the reproduction guide (`README.md`) and the per-view evaluation pipeline of the Sudoku table (`paper/sudoku/`).

## Reproducing the paper

[paper/README.md](paper/README.md) gives the exact commands, outputs, expected numbers and approximate compute for Table 1 and Table 4 (computer vision) and Table 5 and Table 6 (Sudoku).

## Citation

```bibtex
@misc{salvatori2026circular,
  title         = {Circular Predictive Coding Unlocks Effective Depth},
  author        = {Salvatori, Tommaso and Forasassi, Matteo},
  year          = {2026},
  eprint        = {2611.27610},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.27610}
}
```

The same metadata is in [CITATION.cff](CITATION.cff), which GitHub shows as "Cite this repository".
