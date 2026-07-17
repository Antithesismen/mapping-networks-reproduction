"""
Baseline: 直接训练 TargetCNN（不用映射网络），看 44K LeNet 能到多少准确率。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os, sys
sys.path.insert(0, ".")

from models.target_cnn import TargetCNN
from config import DATA_DIR, DEVICE, BATCH_SIZE, MNIST_MEAN, MNIST_STD

EPOCHS = 20
LR = 0.01

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])

for ds_name, ds_cls in [("MNIST", datasets.MNIST), ("FashionMNIST", datasets.FashionMNIST)]:
    train_set = ds_cls(DATA_DIR, train=True, download=True, transform=transform)
    test_set = ds_cls(DATA_DIR, train=False, download=True, transform=transform)
    train_ldr = DataLoader(train_set, BATCH_SIZE, shuffle=True)
    test_ldr = DataLoader(test_set, BATCH_SIZE, shuffle=False)

    model = TargetCNN().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)

    print(f"\n{'='*50}\nDirect Train: {ds_name} (P={model.total_params:,})\n{'='*50}")

    for ep in range(1, EPOCHS + 1):
        model.train()
        total, correct, running_loss = 0, 0, 0.0
        for data, target in train_ldr:
            data, target = data.to(DEVICE), target.to(DEVICE)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(data), target)
            loss.backward()
            opt.step()
            running_loss += loss.item()
            _, pred = torch.max(model(data).data, 1) # re-forward for accuracy (lazy but fine)
            total += target.size(0)
            correct += (pred == target).sum().item()
        train_acc = 100. * correct / total
        train_loss = running_loss / len(train_ldr)

        # test
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in test_ldr:
                data, target = data.to(DEVICE), target.to(DEVICE)
                out = model(data)
                _, pred = torch.max(out, 1)
                total += target.size(0)
                correct += (pred == target).sum().item()
        test_acc = 100. * correct / total

        print(f"Epoch {ep:2d}: Train Loss={train_loss:.4f} Acc={train_acc:.2f}%  Test Acc={test_acc:.2f}%")

    print(f"\n>>> {ds_name} Final Test Acc: {test_acc:.2f}%")
