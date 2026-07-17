# Mapping Networks — Reproduction with Minimal Necessary Fixes

An independent reproduction of **Mapping Networks** (arXiv:2602.19134v1, NIT Rourkela), in which a compact trainable latent vector **z** (1,024 dims) generates *all* parameters of a target CNN through a frozen, z-modulated mapping network. On MNIST / FashionMNIST the mapped network matches direct training with ~43× fewer trainable parameters.

> **⚠️ This is NOT a literal reproduction of the paper.** The paper's Eq. 20–21 are underspecified; a faithful literal implementation **does not work** (reproducible evidence: initial logits std ≈ 13,791; tanh nonlinearity ≈ 0.003). This repo contains three minimal engineering fixes (P0–P2) that make the paper's mechanism actually function. Full analysis: **[REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md)** (中文: [REPRODUCTION_NOTES.zh.md](REPRODUCTION_NOTES.zh.md)). Set `FIXED_MODE = False` in `config.py` to switch back to the literal-paper mode and verify our findings yourself.

**中文 README: [README.zh.md](README.zh.md)**

## Results

| Dataset | Train | Test | Trainable params |
|---|---|---|---|
| MNIST | 97.62% | 97.52% | 1,037 (z=1024 + γ=10 + λ=3) |
| FashionMNIST | 86.15% | 84.86% | same (~43× compression) |

Reference hardware: RTX 4060 Laptop, 40 epochs per dataset (~35 min each on GPU).

## Quick start

### 1. Environment

```bash
# NVIDIA GPU (recommended)
conda env create -f environment.yml && conda activate mapping_net

# CPU-only
conda env create -f environment_cpu.yml && conda activate mapping_net_cpu

python check_env.py        # all checks should pass
```

### 2. Evaluate pretrained checkpoints (~1 min, no training)

Pretrained checkpoints (174 MB each) and datasets are distributed via **GitHub Releases** — download them into `checkpoints/` and `data/` respectively (or just run training, which downloads data automatically). Then:

```bash
python eval_pretrained.py        # MNIST 97.52% / FashionMNIST 84.86%
```

### 3. Smoke test (~30 s)

```bash
python debug_gradient.py         # healthy init: logits std ≈ 1, nonzero grads, loss decreasing
```

### 4. Train

```bash
python main.py                   # MNIST + FashionMNIST, 40 epochs each
python main.py FashionMNIST 18   # single dataset, custom epochs
python baseline_cnn.py           # optional: directly-trained target CNN for comparison
```

Outputs: `checkpoints/` (z, frozen weights, γ, λ, history) and `figures/` (training curves, confusion matrices, conv filters, parameter distributions, λ evolution).

## Repository structure

| File | Role |
|---|---|
| `REPRODUCTION_NOTES.md` | **Deviations from the paper, rationale, reproducible evidence — read before citing** |
| `config.py` | All hyperparameters + `FIXED_MODE` switch |
| `models/mapping_network.py` | Mapping network: θ̂ = 6·tanh(((W+αz)z + b)/3), W orthogonal×10, frozen |
| `models/target_cnn.py` | Target LeNet; θ̂ slicing → per-block de-mean normalization → × trainable per-layer γ |
| `losses.py` | Mapping loss: L_task + λ_st·L_stab + λ_sm·L_smooth + λ_al·L_align |
| `trainer.py` / `evaluator.py` | Training loop / evaluation |
| `eval_pretrained.py` | Load checkpoints and evaluate without training |
| `visualizer.py` | All figure generation |
| `main.py` | Entry point |

## Key fixes over a literal reading of the paper

1. **Per-block de-mean normalization of θ̂** — eliminates the DC (mean) component that ReLU layers amplify ×fan_in per layer (literal impl: initial logits std ≈ 13,791);
2. **W gain ×10 + α = 1e-3** — pushes tanh out of its linear region (~70% of units nonlinear), activating the paper's weight-modulation mechanism;
3. **Trainable per-layer γ (Kaiming-initialized)** — a single z cannot set per-layer scales; 10 extra scalars solve it.

## Citation

If you use this code or the diagnosis in `REPRODUCTION_NOTES.md`, please cite this repository (see `CITATION.cff`, or the "Cite this repository" button on GitHub), and cite the original paper:

> L. S. S. Mukherjee, *Mapping Networks*, arXiv:2602.19134v1, 2026.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
