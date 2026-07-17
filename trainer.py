"""
训练模块 —— 管理映射网络的训练循环。

仅训练隐向量 z 和 lambda 系数。
映射网络的 W_fixed 和 b_fixed 全程冻结。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import DEVICE
from losses import compute_total_loss


def train_one_epoch(
    target_net: nn.Module,
    mapping_net: nn.Module,
    z: nn.Parameter,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    lambda_stab_raw: nn.Parameter,
    lambda_smooth_raw: nn.Parameter,
    lambda_align_raw: nn.Parameter,
    sigma: float,
    epoch: int,
    total_epochs: int,
) -> dict:
    target_net.train()
    mapping_net.train()

    running_loss_map = 0.0
    running_loss_task = 0.0
    running_loss_stab = 0.0
    running_loss_smooth = 0.0
    running_loss_align = 0.0
    running_grad_norm = 0.0
    correct = 0
    total = 0
    num_batches = len(train_loader)

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)

        (loss_map, loss_task, loss_stab, loss_smooth, loss_align,
         output, lambda_stab, lambda_smooth, lambda_align,
        ) = compute_total_loss(
            target_net=target_net,
            mapping_net=mapping_net,
            z=z,
            data=data,
            target=target,
            lambda_stab_raw=lambda_stab_raw,
            lambda_smooth_raw=lambda_smooth_raw,
            lambda_align_raw=lambda_align_raw,
            sigma=sigma,
        )

        optimizer.zero_grad()
        loss_map.backward()

        # 梯度范数 (仅日志, 不裁剪)
        grad_norm = z.grad.norm().item() if z.grad is not None else 0

        optimizer.step()

        running_loss_map += loss_map.item()
        running_loss_task += loss_task.item()
        running_loss_stab += loss_stab.item()
        running_loss_smooth += loss_smooth.item()
        running_loss_align += loss_align.item()
        running_grad_norm += grad_norm

        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

        if (batch_idx + 1) % 100 == 0:
            gz = z.grad.norm().item() if z.grad is not None else 0
            print(f"  Batch [{batch_idx + 1}/{num_batches}] "
                  f"L_map: {loss_map.item():.4f} L_task: {loss_task.item():.4f} "
                  f"Acc: {100.0 * correct / total:.2f}% "
                  f"|gz|={gz:.2f}")

    stats = {
        "loss_map": running_loss_map / num_batches,
        "loss_task": running_loss_task / num_batches,
        "loss_stability": running_loss_stab / num_batches,
        "loss_smooth": running_loss_smooth / num_batches,
        "loss_alignment": running_loss_align / num_batches,
        "accuracy": 100.0 * correct / total,
        "lambda_stab": lambda_stab.item(),
        "lambda_smooth": lambda_smooth.item(),
        "lambda_align": lambda_align.item(),
        "grad_norm": running_grad_norm / num_batches,
    }
    return stats


def train(
    target_net: nn.Module,
    mapping_net: nn.Module,
    z: nn.Parameter,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    lambda_stab_raw: nn.Parameter,
    lambda_smooth_raw: nn.Parameter,
    lambda_align_raw: nn.Parameter,
    sigma: float,
    epochs: int,
    dataset_name: str = "",
    scheduler=None,
) -> list:
    print(f"\n{'='*60}")
    print(f"Start training: {dataset_name}")
    print(f"Epochs: {epochs} | Batch: {train_loader.batch_size} | LR: {optimizer.param_groups[0]['lr']:.5f}")
    n_gains = sum(p.numel() for p in target_net.gains.parameters())
    print(f"Trainable: z={z.numel()} + γ x{n_gains} + lambda x3 = {z.numel()+n_gains+3}  "
          f"(compression ~{mapping_net.P // (z.numel()+n_gains+3)}x)")
    print(f"{'='*60}")

    history = []
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(
            target_net=target_net, mapping_net=mapping_net, z=z,
            train_loader=train_loader, optimizer=optimizer,
            lambda_stab_raw=lambda_stab_raw, lambda_smooth_raw=lambda_smooth_raw,
            lambda_align_raw=lambda_align_raw,
            sigma=sigma, epoch=epoch, total_epochs=epochs,
        )
        if scheduler is not None:          # P2: cosine 退火, 每个 epoch 步进
            scheduler.step()
        stats["epoch"] = epoch
        stats["dataset"] = dataset_name
        history.append(stats)

        print(f"Epoch [{epoch}/{epochs}] "
              f"| L_map: {stats['loss_map']:.4f} | L_task: {stats['loss_task']:.4f} "
              f"| Acc: {stats['accuracy']:.2f}% "
              f"| lam: [{stats['lambda_stab']:.4f},{stats['lambda_smooth']:.4f},{stats['lambda_align']:.4f}] "
              f"| grad: {stats['grad_norm']:.2f} | lr: {optimizer.param_groups[0]['lr']:.5f}")

    print(f"{dataset_name} done.\n")
    return history
