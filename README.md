# CircularEP-fast

The same circular predictive coding models as [CircularEP](https://github.com/rel-int/CircularEP), the same recipes, the same local learning rule, trained **about 2–4× faster** on one H100.

Every trainer gains one flag. `--engine fast` swaps the JAX reference for a GPU engine that computes the same thing with less waiting and less precision where it doesn't matter. The JAX reference is still there and still the default.

```bash
python -m vision.train --dataset cifar100 --engine fast
python -m sudoku.train --engine fast
python -m recursive.train --engine fast
```

## Results

One run per model (seed 0) on one H100, scored exactly as in the paper. Every run lands inside the paper's range.

| Model | Paper (mean ± s.d.) | Fast engine | Faster per epoch |
|---|---|---|---|
| CIFAR-10 | 93.54 ± 0.11 | **93.82** | `████▍` 2.2× |
| CIFAR-100 | 72.38 ± 0.32 | **72.46** | `████▊` 2.4× |
| ImageNet32 | 39.31 ± 0.24 | **39.33** | `███▊ ` 1.9× |
| Sudoku, standard | 66.4 ± 3.4 | **68.46** | `████████` 4.0× |
| Sudoku, recursive | 84.4 ± 4.2 | **86.77** | `███████▌` 3.8× |

Computer vision: best top-1 accuracy (%). Sudoku: single-view board accuracy (%) on the 18,000 test boards.

In wall-clock terms: the recursive Sudoku model trains in **2.2 h instead of about 7.7 h**, ImageNet32 in **2.7 h instead of about 5 h**, and CIFAR-100 in **23.5 min**.

## What changes, and what doesn't

**Nothing about the learning changes.** The free phase, the ±β nudged phases, the local weight update, every hyperparameter, every iteration count, the data order, the augmentation, the evaluation and the checkpoint selection are the original ones.

**Only the arithmetic changes:**

- many small GPU operations fused into a few hand-written kernels, and whole training steps replayed as CUDA graphs;
- half-precision matrix multiplies with FP32 accumulation, wherever they match the reference;
- samples whose free phase has already converged stop iterating early.

Because the arithmetic differs, the fast engines don't reproduce the reference runs bit for bit. They land in the same place: each fast engine's gradients are at least as close to exact FP32 as the reference's own default TF32 arithmetic, checked on trained weights. For the standard Sudoku model we also ran both engines from the same seed: 68.46% fast, 68.23% JAX.

## Why Sudoku gains more than vision

The Sudoku networks are small. A training step is thousands of tiny operations, and the GPU spends most of its time starting them and moving data between them. Fusing them into a few kernels removes most of that waiting, so these models gain about 4×.

The vision networks spend their time in large convolutions that already keep the GPU busy. Half precision roughly doubles their speed, and then the arithmetic itself is the limit, so these models gain about 2×.

## Good to know

- Each number is a single seed; the paper's numbers average several.
- The Sudoku engines compile their CUDA source with `nvcc` for Hopper GPUs (sm_90a) on first use. All fast engines need the CUDA build of PyTorch; they were tested with PyTorch 2.7.1, Triton 3.3.1 and CUDA 12.9.
- `sudoku/tools/`, `recursive/tools/` and `vision/tools/` compare a fast engine's gradients with the JAX reference and time it.
- Installation, data and the full reproduction guide are as on [main](https://github.com/rel-int/CircularEP); see also [paper/README.md](paper/README.md).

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
