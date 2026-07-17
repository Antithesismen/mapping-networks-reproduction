# Mapping Networks — Independent Reproduction

An independent PyTorch reproduction of the core experiment of **Mapping Networks** (arXiv:2602.19134v1): train *only* a low-dimensional latent vector **z** (1,024 dims) through a **frozen, z-modulated mapping network** that generates all parameters of a target CNN, and match the accuracy of direct training on MNIST / FashionMNIST.

> **⚠️ This is NOT a literal reproduction.** Eq. 20–21 of the paper are underspecified, and a reasonable literal implementation does not train (reproducible evidence: initial logit std ≈ 13,791, tanh nonlinearity ≈ 0.003). This repository applies **three minimal engineering fixes (P0–P2)** that make the mechanism claimed by the paper actually work — see **[REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md)** for the full diagnosis and evidence (currently in Chinese, English translation in progress). Set `FIXED_MODE = False` in `config.py` to switch back to the literal-paper mode and verify the diagnosis yourself.

## Results

Reference results (RTX 4060 Laptop, 40 epochs):

| Dataset      | Train   | Test    | Trainable parameters              |
|--------------|---------|---------|-----------------------------------|
| MNIST        | 97.62 % | 97.52 % | 1,037 (z = 1,024 + γ = 10 + λ = 3) |
| FashionMNIST | 86.15 % | 84.86 % | same (43× compression vs. target) |

Same-architecture direct-training baseline: FashionMNIST ≈ 85.8 %.

## Installation

**With an NVIDIA GPU (recommended):**

```bash
conda env create -f environment.yml      # python 3.10 + pytorch CUDA 12.1
conda activate mapping_net
```

**CPU only:**

```bash
conda env create -f environment_cpu.yml
conda activate mapping_net_cpu
```

Verify the environment:

```bash
python check_env.py        # every check should print ✅
```

MNIST / FashionMNIST are downloaded automatically by torchvision on first run (into `data/`).

## Quick sanity check (≈ 30 s)

```bash
python debug_gradient.py
```

Healthy output: initial logit std ≈ 1, non-zero gradients, and a decreasing loss over a 20-step mini-training.

## Training

```bash
python main.py                          # MNIST + FashionMNIST, 40 epochs each
python main.py FashionMNIST 18          # one dataset, custom epoch count
python baseline_cnn.py                  # optional: train the target CNN directly as baseline
```

**Outputs:**

- `checkpoints/checkpoint_<dataset>.pt` — z, frozen weights, γ, λ, training history
- `figures/` — training curves, confusion matrices, kernels, parameter distributions, λ evolution

Inspect a checkpoint's contents:

```bash
python view_checkpoint.py
```

## Evaluating pretrained checkpoints

Pretrained checkpoints (174 MB each) are **not tracked in git** due to their size; they can be regenerated with `python main.py` (≈ 35 min/dataset on GPU) or attached to a GitHub Release. When `checkpoints/checkpoint_MNIST.pt` and `checkpoints/checkpoint_FashionMNIST.pt` are present:

```bash
python eval_pretrained.py                 # evaluate both datasets
python eval_pretrained.py MNIST           # evaluate one dataset
```

Expected output: `MNIST 97.52%`, `FashionMNIST 84.86%`.

## Repository structure

| File                        | Purpose                                                                 |
|-----------------------------|-------------------------------------------------------------------------|
| `REPRODUCTION_NOTES.md`     | **Deviations from the paper, rationale, reproducible evidence (read before citing)** |
| `config.py`                 | All hyperparameters (d, α, W gain, lr, epochs, loss weights, `FIXED_MODE` switch) |
| `models/mapping_network.py` | Mapping network: θ̂ = 6·tanh(((W + αz)z + b)/3), W orthogonal ×10, frozen |
| `models/target_cnn.py`      | Target LeNet; θ̂ slicing → per-block de-mean normalization → per-layer trainable γ |
| `losses.py`                 | Mapping loss: L_task + λ_st·L_stab + λ_sm·L_smooth + λ_al·L_align        |
| `trainer.py` / `evaluator.py` | Training loop / test evaluation                                       |
| `eval_pretrained.py`        | Evaluate from pretrained checkpoints                                    |
| `visualizer.py`             | All figure generation                                                   |
| `main.py`                   | Entry point                                                             |

## Key design fixes (vs. literal Eq. 20–21)

1. **Per-block de-mean normalization of θ̂** — removes the global mean of θ̂, which is amplified layer-by-layer (× fan_in) through ReLUs into a DC blow-up (initial logit std ≈ 13,791 when unfixed).
2. **W gain ×10 with α = 1e-3** — pushes tanh out of its linear region so the paper's weight-modulation mechanism (α‖z‖²) actually engages.
3. **Per-layer trainable γ (Kaiming init)** — a single z cannot allocate per-layer scales by itself; 10 extra scalars solve this.

## Verifying the diagnosis

`config.py` contains a mode switch:

```python
FIXED_MODE = False   # literal-paper mode: W_GAIN=1, α=5e-5, no normalization
FIXED_MODE = True    # fixed mode (default)
```

```bash
# In literal mode, the diagnostics reproduce: logits blow up (~1e4),
# non-zero per-layer weight means, tanh entirely in its linear region
python debug_gradient.py
```

| Configuration                       | Initial logit std | Test accuracy              |
|-------------------------------------|-------------------|----------------------------|
| Literal (FIXED_MODE=False)          | ~13,791           | 77.38 % (FMNIST, 20 ep)    |
| Std fix only, no de-mean            | ~245              | 68.24 % (FMNIST, 10 ep)    |
| Full fixes (FIXED_MODE=True)        | **~2.2**          | **84.86 %** (FMNIST, 40 ep) |

## FAQ

- **Memory:** W_fixed is 44,426 × 1,024 float32 ≈ 174 MB — any modest GPU/RAM is fine.
- **Training time:** ≈ 35 min/dataset on GPU (40 ep); 3–5 h/dataset on CPU. Try `python main.py MNIST 10` for a quick end-to-end run.
- **Why are checkpoints so large?** They store the frozen W_fixed (174 MB): W is random-orthogonal, and without it the same network cannot be reconstructed from z.
- **Scope:** We do **not** claim the paper's results are wrong — only that its public text (Eq. 20–21) is underspecified. The paper's best numbers (e.g., FMNIST 94.83 %) come from layer-wise training (LWT) with larger target networks, which this reproduction does not cover.

## Citation

If you use this code or its diagnostic findings in your research, please cite this repository (see [CITATION.cff](CITATION.cff)) together with the original paper:

```bibtex
@article{mukherjee2026mapping,
  title   = {Mapping Networks},
  author  = {Mukherjee, Lord Sen Shyamapada},
  journal = {arXiv preprint arXiv:2602.19134},
  year    = {2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
