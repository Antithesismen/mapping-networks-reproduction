"""
评估模块 —— 在测试集上评估由映射网络生成的目标网络性能。
提供整体准确率、逐类准确率、混淆矩阵等评估指标。
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional

from config import DEVICE


@torch.no_grad()
def evaluate(
    target_net: nn.Module,
    mapping_net: nn.Module,
    z: torch.Tensor,
    test_loader: DataLoader,
    num_classes: int = 10,
) -> dict:
    """
    在测试集上评估目标网络。

    步骤:
      1. 用映射网络从 z 生成目标网络参数
      2. 在测试集上逐批推理
      3. 汇总准确率、逐类准确率、混淆矩阵

    Args:
        target_net: 目标网络
        mapping_net: 映射网络
        z: 隐向量 (d,)
        test_loader: 测试数据加载器
        num_classes: 类别数

    Returns:
        results: {
            "accuracy": float,
            "per_class_accuracy": list[float],
            "confusion_matrix": Tensor (num_classes, num_classes),
            "total_samples": int,
            "correct_samples": int,
        }
    """
    target_net.eval()
    mapping_net.eval()

    # 生成目标网络参数
    theta_flat, _ = mapping_net(z)
    target_net.update_parameters(theta_flat)

    correct = 0
    total = 0
    # 混淆矩阵
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    # 逐类统计
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)

    for data, target in test_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        output = target_net(data)
        _, predicted = torch.max(output, 1)

        total += target.size(0)
        correct += (predicted == target).sum().item()

        # 更新混淆矩阵
        for t, p in zip(target.cpu(), predicted.cpu()):
            confusion[t, p] += 1

        # 更新逐类统计
        for c in range(num_classes):
            mask = (target == c)
            class_total[c] += mask.sum().item()
            class_correct[c] += (predicted[mask] == c).sum().item()

    # 计算逐类准确率
    per_class_accuracy = []
    for c in range(num_classes):
        if class_total[c] > 0:
            per_class_accuracy.append(100.0 * class_correct[c].item() / class_total[c].item())
        else:
            per_class_accuracy.append(0.0)

    results = {
        "accuracy": 100.0 * correct / total if total > 0 else 0.0,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion,
        "total_samples": total,
        "correct_samples": correct,
    }
    return results


def print_evaluation(results: dict, dataset_name: str = ""):
    """格式化打印评估结果。"""
    print(f"\n{'='*50}")
    print(f"测试评估: {dataset_name}")
    print(f"{'='*50}")
    print(f"总样本数:   {results['total_samples']}")
    print(f"正确数:     {results['correct_samples']}")
    print(f"整体准确率: {results['accuracy']:.2f}%")
    print(f"\n逐类准确率:")
    for c, acc in enumerate(results["per_class_accuracy"]):
        bar = "█" * int(acc // 5) + "░" * (20 - int(acc // 5))
        print(f"  Class {c}: {acc:6.2f}%  {bar}")
    print(f"{'='*50}\n")
