"""
主入口 —— 编排完整实验流程 (P0-P2 修复版)。

用法:
  python main.py                      # 按 config 跑全部数据集, EPOCHS 轮
  python main.py FashionMNIST 18      # 只跑指定数据集, 覆盖 epoch 数
"""
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    DEVICE, DATA_DIR, FIGURE_DIR, CHECKPOINT_DIR,
    D_LATENT, ALPHA, W_GAIN, SIGMA, EPOCHS, BATCH_SIZE, LEARNING_RATE,
    INIT_LAMBDA_STABILITY, INIT_LAMBDA_SMOOTH, INIT_LAMBDA_ALIGN,
    MNIST_MEAN, MNIST_STD, DATASETS, LAMBDA_LR_RATIO, USE_COSINE,
)
from models import TargetCNN, MappingNetwork
from trainer import train
from evaluator import evaluate, print_evaluation
from visualizer import generate_all_visualizations, plot_test_comparison


def build_data_loaders(batch_size: int) -> dict:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    loaders = {}
    for name, ds_cls in [("MNIST", datasets.MNIST), ("FashionMNIST", datasets.FashionMNIST)]:
        train_set = ds_cls(DATA_DIR, train=True, download=True, transform=transform)
        test_set = ds_cls(DATA_DIR, train=False, download=True, transform=transform)
        loaders[name] = (
            DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(test_set, batch_size=batch_size, shuffle=False),
        )
        print(f"Data loaded: {name} (train={len(train_set)}, test={len(test_set)})")
    return loaders


def create_training_state(target_net):
    """可训练参数: z + 3个λ + 每层增益γ (P0)。"""
    z = nn.Parameter(torch.randn(D_LATENT, device=DEVICE), requires_grad=True)
    lam_stab = nn.Parameter(torch.tensor(INIT_LAMBDA_STABILITY, device=DEVICE), requires_grad=True)
    lam_smooth = nn.Parameter(torch.tensor(INIT_LAMBDA_SMOOTH, device=DEVICE), requires_grad=True)
    lam_align = nn.Parameter(torch.tensor(INIT_LAMBDA_ALIGN, device=DEVICE), requires_grad=True)
    optimizer = optim.Adam([
        {"params": [z], "lr": LEARNING_RATE},
        {"params": list(target_net.gains.parameters()), "lr": LEARNING_RATE},
        {"params": [lam_stab, lam_smooth, lam_align], "lr": LEARNING_RATE * LAMBDA_LR_RATIO},
    ])
    return z, lam_stab, lam_smooth, lam_align, optimizer


def main():
    # CLI: python main.py [dataset] [epochs]
    ds_filter = sys.argv[1] if len(sys.argv) > 1 else None
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else EPOCHS
    datasets_to_run = [ds_filter] if ds_filter else DATASETS

    print("=" * 60)
    print("Mapping Network Reproduction (P0-P2 fixed)")
    print(f"Device: {DEVICE}  |  d: {D_LATENT}  |  alpha: {ALPHA}  |  W gain: {W_GAIN}")
    print(f"Epochs: {epochs}  |  Batch: {BATCH_SIZE}  |  LR: {LEARNING_RATE}  |  cosine: {USE_COSINE}")
    print("=" * 60)

    data_loaders = build_data_loaders(BATCH_SIZE)

    target_net = TargetCNN().to(DEVICE)
    print(f"\nTarget CNN params P: {target_net.total_params:,} "
          f"(+ {sum(p.numel() for p in target_net.gains.parameters())} trainable gains)")

    mapping_net = MappingNetwork(d=D_LATENT, P=target_net.total_params,
                                 alpha=ALPHA, w_gain=W_GAIN).to(DEVICE)
    print(f"Mapping: W_fixed {list(mapping_net.W_fixed.shape)} [frozen, orthogonal×{W_GAIN}], "
          f"b_fixed {list(mapping_net.b_fixed.shape)} [frozen], 6*tanh(x/3)")
    print(f"W_fixed memory: {mapping_net.W_fixed.numel() * 4 / 1024**2:.1f} MB")

    all_history = {}
    all_test_results = {}
    all_z = {}

    for ds_name in datasets_to_run:
        print(f"\n{'#'*60}")
        print(f"#  Dataset: {ds_name}")
        print(f"{'#'*60}")

        train_loader, test_loader = data_loaders[ds_name]
        z, lam_stab, lam_smooth, lam_align, optimizer = create_training_state(target_net)
        scheduler = (optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                     if USE_COSINE else None)

        history = train(
            target_net=target_net, mapping_net=mapping_net, z=z,
            train_loader=train_loader, optimizer=optimizer,
            lambda_stab_raw=lam_stab, lambda_smooth_raw=lam_smooth,
            lambda_align_raw=lam_align,
            sigma=SIGMA, epochs=epochs, dataset_name=ds_name,
            scheduler=scheduler,
        )
        all_history[ds_name] = history

        test_results = evaluate(target_net, mapping_net, z, test_loader)
        all_test_results[ds_name] = test_results
        all_z[ds_name] = z.detach().clone()
        print_evaluation(test_results, ds_name)

        # ---- 保存 checkpoint ----
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_{ds_name}.pt")
        torch.save({
            "dataset": ds_name,
            "z": z.detach().cpu(),
            "W_fixed": mapping_net.W_fixed.detach().cpu(),   # 已含 W_GAIN
            "b_fixed": mapping_net.b_fixed.detach().cpu(),
            "gains": {k: v.detach().cpu() for k, v in target_net.gains.items()},
            "lambda_stab": lam_stab.detach().cpu(),
            "lambda_smooth": lam_smooth.detach().cpu(),
            "lambda_align": lam_align.detach().cpu(),
            "test_accuracy": test_results["accuracy"],
            "history": history,
            "P": target_net.total_params,
            "d": D_LATENT,
            "alpha": ALPHA,
            "w_gain": W_GAIN,
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

        generate_all_visualizations(history, test_results, target_net, mapping_net, z, ds_name)

    if len(datasets_to_run) > 1:
        print("\n" + "=" * 60)
        plot_test_comparison(all_test_results, datasets_to_run)

    print("\nFinal Results:")
    print("=" * 60)
    for name in datasets_to_run:
        ta = all_history[name][-1]["accuracy"]
        te = all_test_results[name]["accuracy"]
        print(f"  {name:20s}  Train: {ta:.2f}%  |  Test: {te:.2f}%")
    print(f"\nFigures saved to: {FIGURE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
