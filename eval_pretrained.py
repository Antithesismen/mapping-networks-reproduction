# -*- coding: utf-8 -*-
"""
加载预训练 checkpoint 直接评估 —— 无需训练。

用法:
  python eval_pretrained.py                 # 评估全部已有 checkpoint
  python eval_pretrained.py MNIST           # 只评估指定数据集
"""
import os
import sys
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE, DATA_DIR, CHECKPOINT_DIR, MNIST_MEAN, MNIST_STD, BATCH_SIZE
from models import TargetCNN, MappingNetwork


def load_pretrained(ds_name: str):
    """从 checkpoint 重建映射网络 + 目标网络, 返回 (target, mapping, z, ckpt)。"""
    path = os.path.join(CHECKPOINT_DIR, f"checkpoint_{ds_name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    target = TargetCNN().to(DEVICE)
    for k, v in ckpt["gains"].items():              # 恢复训练好的每层 γ
        target.gains[k].data = v.to(DEVICE).clone()

    mapping = MappingNetwork(d=ckpt["d"], P=ckpt["P"], alpha=ckpt["alpha"],
                             w_gain=ckpt.get("w_gain", 10.0)).to(DEVICE)
    mapping.W_fixed.data = ckpt["W_fixed"].to(DEVICE)   # 覆盖为保存的冻结权重
    mapping.b_fixed.data = ckpt["b_fixed"].to(DEVICE)

    z = ckpt["z"].to(DEVICE)
    return target, mapping, z, ckpt


@torch.no_grad()
def evaluate(ds_name: str) -> float:
    target, mapping, z, ckpt = load_pretrained(ds_name)
    target.eval()

    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize(MNIST_MEAN, MNIST_STD)])
    ds_cls = {"MNIST": datasets.MNIST, "FashionMNIST": datasets.FashionMNIST}[ds_name]
    test_set = ds_cls(DATA_DIR, train=False, download=True, transform=tf)
    loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    theta_flat, _ = mapping(z)
    target.update_parameters(theta_flat)

    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (target(x).argmax(1) == y).sum().item()
        total += y.size(0)
    acc = 100.0 * correct / total
    print(f"[{ds_name}] 测试准确率: {acc:.2f}%   "
          f"(checkpoint 记录: {ckpt['test_accuracy']:.2f}%, "
          f"训练 {len(ckpt.get('history', []))} epochs)")
    return acc


def main():
    names = [sys.argv[1]] if len(sys.argv) > 1 else ["MNIST", "FashionMNIST"]
    print(f"device: {DEVICE}")
    for n in names:
        evaluate(n)


if __name__ == "__main__":
    main()
