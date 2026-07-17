# Reproduction Notes

**This repository is NOT a literal (verbatim) reproduction of the original paper. It is a "faithful-framework reproduction + minimal necessary engineering fixes."**
This document states exactly what is faithful to the paper, where we deviate, why the deviations are necessary, and how you can verify every claim yourself.

中文版本: [REPRODUCTION_NOTES.zh.md](REPRODUCTION_NOTES.zh.md)

---

## 1. Relationship to the original paper

Original paper: *Mapping Networks* (arXiv:2602.19134v1, NIT Rourkela).

This implementation **fully preserves** the paper's core framework:

- Only the low-dimensional latent vector **z** is trained; the target network is never trained (gradients flow back to z through the mapping network only);
- Mapping weights **W** are orthogonally initialized and frozen throughout;
- Weight modulation: w_ij ← w_ij + α·z_i (paper Eq. 20);
- θ̂ = σ(W·z + b) generates all target parameters, sliced and reshaped per layer (Eq. 21–23);
- Mapping loss L_map = L_task + λ_st·L_stab + λ_sm·L_smooth + λ_al·L_align with trainable λ (Eq. 26–30);
- Single-latent-vector training (SLVT).

**Different target network**: the paper uses custom CNN1/CNN2 (108K–537K params); we use a standard LeNet (44,426 params) for methodological validation. Absolute numbers should therefore not be compared point-by-point with the paper; the meaningful comparison is "mapped network vs. direct-training baseline of the *same* architecture."

## 2. The three engineering fixes (where we deviate)

The paper's Eq. 20–21 leave multiple implementation details **unspecified** (value of α, activation function, bias handling, weight scale, training hyperparameters). We found that **a reasonable literal implementation of Eq. 20–21 does not work**, exhibiting three measurable, reproducible pathologies. Each fix below makes a mechanism the paper claims actually hold:

### P0: Per-block de-mean normalization of θ̂ + trainable per-layer γ

- **Problem (reproducible)**: in the literal implementation θ̂ has a nonzero global mean (measured +0.095, from the always-positive uniform shift α‖z‖² and the sampled mean of the frozen bias b). This mean (DC component) is amplified by a factor of fan_in per ReLU layer, producing initial logits with std ≈ **13,791** — softmax is fully saturated, early training is wasted "putting out the fire," and ‖z‖ ultimately shrinks in the wrong direction.
- **Fix**: `w_l = γ_l · (θ̂_l − mean)/std` with only 2 extra scalars per layer (γ_w, γ_b, Kaiming-initialized; 10 params total).
- **Mentioned in the paper?** No. This is an independent engineering contribution of this repository.

### P1: W gain ×10, α raised to 1e-3

- **Problem (reproducible)**: orthogonal W ∈ R^{P×d} has entries ~1/√P, giving pre-activation std ≈ 0.15; 6·tanh(x/3) stays in its linear region forever — measured nonlinearity ‖θ̂ − 2·pre‖/‖θ̂‖ ≈ **0.003**, with **0%** of units in the nonlinear region (|pre| > 1). The map degenerates to a random linear projection, and the Eq. 20 modulation (α‖z‖²) is a ~0.02 uniform offset that does nothing; the paper's Table 7 modulation ablation (±2–4%) cannot be reproduced in this regime.
- **Fix**: keep W's directions orthogonal but scale ×10 (pre-activation std → ~1.5, ~70% of units nonlinear); α = 1e-3 following the constraint α ≲ W_GAIN/√(d·P) ≈ 1.5e-3.
- **Mentioned in the paper?** No (α is only described as "a small modulation scale").

### P2: Training configuration

Cosine LR annealing, 40 epochs, lr(z) = 0.01. The paper gives no training hyperparameters; these are standard choices.

## 3. Before/after (reproducible evidence)

Same implementation, toggling only the fixes (FashionMNIST, d = 1024):

| Configuration | Initial logits std | Test accuracy |
|---|---|---|
| Literal (FIXED_MODE=False) | ~13,791 | 77.38% (20 ep); further training *degrades* it |
| Std-calibration only (no de-mean) | ~245 | 68.24% (10 ep) |
| Full fixes (FIXED_MODE=True) | **~2.2** | **84.86%** (40 ep) |

MNIST: literal 87.95% → fixed **97.52%**. Direct-training baseline of the same LeNet: FashionMNIST 85.8%.

## 4. Verify it yourself

`config.py` contains a mode switch:

```python
FIXED_MODE = False   # literal-paper mode: W_GAIN=1, α=5e-5, no normalization
FIXED_MODE = True    # fixed mode (default)
```

```bash
# In literal mode, the diagnosis reproduces: logits std explodes (~3e4),
# nonzero per-layer weight means, tanh entirely in its linear region
python debug_gradient.py
```

## 5. Honesty statement

1. We **do not claim** the paper's results are wrong. We claim that the paper's public text (Eq. 20–21 and prose) is **underspecified**, and that the authors' actual implementation must contain normalization/scaling steps not described in the paper — otherwise the reported numbers are unattainable.
2. Our P0–P2 fixes are the *minimal* additions within the paper's own framework (z-only training, frozen W, tanh output) that close this gap. **The fixes themselves constitute an independent contribution of this repository.**
3. The paper's best reported results (e.g., FashionMNIST 94.83%) use layer-wise training (LWT) and larger target networks; LWT is not covered here and is left as future work.

If you use this code or the diagnosis above, please cite this repository (see `CITATION.cff`).
