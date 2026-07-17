"""
查看 checkpoint —— 隐向量 z、固定权重、生成的目标网络各层 W/B 分布。
用法: python inspect.py [checkpoint_path]
"""
import torch
import sys
import os
sys.path.insert(0, ".")

from config import CHECKPOINT_DIR, FIGURE_DIR, D_LATENT, ALPHA
from models import TargetCNN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def inspect(checkpoint_path: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    ds = ckpt["dataset"]
    z = ckpt["z"]
    W = ckpt["W_fixed"]
    b = ckpt["b_fixed"]
    lam = (ckpt["lambda_stab"], ckpt["lambda_smooth"], ckpt["lambda_align"])
    acc = ckpt["test_accuracy"]
    P = ckpt["P"]
    d = ckpt["d"]
    alpha = ckpt.get("alpha", ALPHA)
    gains = ckpt.get("gains")            # P0: 训练后的 γ (旧 checkpoint 没有)
    history = ckpt.get("history", [])

    print("=" * 60)
    print(f"Checkpoint: {ds}")
    print(f"  P={P:,}  d={d}  α={alpha}  测试准确率: {acc:.2f}%")
    print(f"  λ: [{lam[0].item():.4f}, {lam[1].item():.4f}, {lam[2].item():.4f}]")
    print(f"  ||z||² = {z.norm().item()**2:.2f}  (α·||z||² = {alpha * z.norm().item()**2:.5f})")
    print(f"  z: mean={z.mean().item():+.4f} std={z.std().item():.4f}")
    print(f"=" * 60)

    # ---- 生成 θ̂ ----
    with torch.no_grad():
        z_t = z.clone()
        theta_flat = 6.0 * torch.tanh(((W + alpha * z_t) @ z_t + b) / 3.0)

    print(f"\nθ̂ = 6·tanh((W·z + α·||z||² + b)/3)")
    print(f"  min={theta_flat.min():+.4f}  max={theta_flat.max():+.4f}")
    print(f"  mean={theta_flat.mean():+.4f}  std={theta_flat.std():+.4f}")

    # ---- 切片到目标 CNN 各层 (加载训练好的 γ, 如有) ----
    target = TargetCNN()
    if gains is not None:
        for k, v in gains.items():
            target.gains[k].data = v.clone()
    target.update_parameters(theta_flat)

    layers = []
    for info in target.layer_shapes:
        mod = getattr(target, info["name"])
        w_arr = mod.weight.data.numpy().flatten()
        b_arr = mod.bias.data.numpy().flatten() if info["b_size"] > 0 else None
        layer_type = type(mod).__name__
        layers.append(dict(
            name=info["name"], type=layer_type,
            w=w_arr, b=b_arr,
            w_size=info["w_size"], b_size=info["b_size"],
        ))

    # ---- 打印统计表 ----
    print(f"\n{'Layer':<10} {'Type':<10} {'W mean':>9} {'W std':>8} {'B mean':>9} {'B std':>8}")
    print("-" * 58)
    for l in layers:
        wm, ws = l["w"].mean(), l["w"].std()
        bm, bs = (0.0, 0.0)
        if l["b"] is not None:
            bm, bs = l["b"].mean(), l["b"].std()
        print(f"{l['name']:<10} {l['type']:<10} {wm:+9.4f} {ws:8.4f} {bm:+9.4f} {bs:8.4f}")

    # ---- 图1: W 和 B 分别画 ----
    n = len(layers)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.5 * n))
    if n == 1:
        axes = [axes]
    for i, l in enumerate(layers):
        ax_w = axes[i][0]
        ax_w.hist(l["w"], bins=80, color="#4C72B0", edgecolor="white", alpha=0.85, density=True)
        ax_w.axvline(x=0, color="red", linestyle="--", linewidth=0.6)
        ax_w.set_title(f"{l['name']} ({l['type']}) — Weight  n={l['w_size']:,}")
        ax_w.set_xlabel("value")
        ax_w.text(0.98, 0.95, f"μ={l['w'].mean():+.3f} σ={l['w'].std():.3f}",
                  transform=ax_w.transAxes, ha="right", va="top", fontsize=8,
                  bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

        ax_b = axes[i][1]
        if l["b"] is not None:
            ax_b.hist(l["b"], bins=40, color="#DD8452", edgecolor="white", alpha=0.85, density=True)
            ax_b.axvline(x=0, color="red", linestyle="--", linewidth=0.6)
            ax_b.set_title(f"{l['name']} — Bias  n={l['b_size']}")
            ax_b.text(0.98, 0.95, f"μ={l['b'].mean():+.3f} σ={l['b'].std():.3f}",
                      transform=ax_b.transAxes, ha="right", va="top", fontsize=8,
                      bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
        else:
            ax_b.axis("off")
        ax_b.set_xlabel("value")

    fig.suptitle(f"Target CNN — Weight & Bias ({ds}, acc={acc:.1f}%)", fontsize=13)
    plt.tight_layout()
    p1 = os.path.join(FIGURE_DIR, f"layer_params_{ds}.png")
    fig.savefig(p1, bbox_inches="tight")
    print(f"图1: {p1}")
    plt.close(fig)

    # ---- 图2: 同一层 W vs B 重叠 ----
    fig, axes = plt.subplots(n, 1, figsize=(12, 2 * n))
    if n == 1:
        axes = [axes]
    for i, l in enumerate(layers):
        ax = axes[i]
        ax.hist(l["w"], bins=80, color="#4C72B0", alpha=0.6, density=True,
                label=f"Weight (n={l['w_size']:,})")
        if l["b"] is not None:
            ax.hist(l["b"], bins=40, color="#DD8452", alpha=0.7, density=True,
                    label=f"Bias (n={l['b_size']})")
        ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(l["name"])
        ax.legend(fontsize=7)
    fig.suptitle(f"W vs B Overlay — {ds} (acc={acc:.1f}%)", fontsize=13)
    plt.tight_layout()
    p2 = os.path.join(FIGURE_DIR, f"w_vs_b_{ds}.png")
    fig.savefig(p2, bbox_inches="tight")
    print(f"图2: {p2}")
    plt.close(fig)

    # ---- 图3: z 直方图 ----
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(z.numpy(), bins=60, color="#4C72B0", edgecolor="white", alpha=0.8)
    ax.axvline(x=0, color="red", linestyle="--", alpha=0.5)
    ax.set_title(f"z distribution ({ds})")
    p3 = os.path.join(FIGURE_DIR, f"z_dist_{ds}.png")
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    print(f"Done. 3 张图 → {FIGURE_DIR}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        files = sorted(
            [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pt")],
            key=lambda x: os.path.getmtime(os.path.join(CHECKPOINT_DIR, x)),
            reverse=True)
        if not files:
            print(f"未找到 checkpoint ({CHECKPOINT_DIR})")
            sys.exit(1)
        path = os.path.join(CHECKPOINT_DIR, files[0])
        print(f"使用: {files[0]}")
    inspect(path)
