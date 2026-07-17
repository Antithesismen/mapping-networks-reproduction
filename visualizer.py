"""
可视化模块 —— 绘制训练曲线、评估结果、卷积核、参数分布等。
所有图片保存到 figures/ 目录。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
import torch
from typing import List, Optional

from config import FIGURE_DIR

# 全局样式设置
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.figsize": (10, 6),
})


# ============================================================
# 1. 训练曲线
# ============================================================
def plot_training_curves(
    history: List[dict],
    dataset_name: str = "",
    save: bool = True,
):
    """
    绘制训练过程中的损失和准确率变化曲线。

    包含两个子图:
      (a) 总损失 L_map + 各分量损失
      (b) 训练准确率

    Args:
        history: trainer.train() 返回的列表，每个元素为一个 epoch 的统计
        dataset_name: 数据集名称，用于文件名
        save: 是否保存图片
    """
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- (a) 损失曲线 ----
    ax = axes[0]
    ax.plot(epochs, [h["loss_map"] for h in history], "k-o", linewidth=2,
            markersize=5, label="L_map (total)")
    ax.plot(epochs, [h["loss_task"] for h in history], "b--s", linewidth=1,
            markersize=4, label="L_task")
    ax.plot(epochs, [h["loss_stability"] for h in history], "r--^", linewidth=1,
            markersize=4, label="L_stability")
    ax.plot(epochs, [h["loss_smooth"] for h in history], "g--D", linewidth=1,
            markersize=4, label="L_smooth")
    ax.plot(epochs, [h["loss_alignment"] for h in history], "m--v", linewidth=1,
            markersize=4, label="L_alignment")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Losses - {dataset_name}")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # ---- (b) 准确率曲线 ----
    ax = axes[1]
    ax.plot(epochs, [h["accuracy"] for h in history], "b-o", linewidth=2,
            markersize=6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Training Accuracy - {dataset_name}")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    # 标注最终准确率
    final_acc = history[-1]["accuracy"]
    ax.annotate(f"{final_acc:.1f}%", xy=(epochs[-1], final_acc),
                xytext=(epochs[-1] - 1, final_acc + 2),
                arrowprops=dict(arrowstyle="->", color="darkred"),
                fontsize=10, color="darkred", fontweight="bold")

    plt.tight_layout()
    if save:
        filename = f"training_curves_{dataset_name}.png"
        filepath = os.path.join(FIGURE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] 训练曲线已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 2. 测试准确率对比柱状图
# ============================================================
def plot_test_comparison(
    results: dict,
    dataset_names: List[str],
    save: bool = True,
):
    """
    绘制多个数据集的测试准确率对比柱状图。

    Args:
        results: {dataset_name: evaluate() 返回的 dict}
        dataset_names: 数据集名称列表
    """
    accuracies = [results[name]["accuracy"] for name in dataset_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars = ax.bar(dataset_names, accuracies, color=colors[:len(dataset_names)],
                  edgecolor="black", linewidth=0.8, width=0.5)

    # 在柱子上标注数值
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{acc:.2f}%", ha="center", va="bottom", fontweight="bold",
                fontsize=12)

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Test Accuracy Comparison")
    ax.set_ylim(0, max(accuracies) * 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save:
        filepath = os.path.join(FIGURE_DIR, "test_accuracy_comparison.png")
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] 测试对比图已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 3. 混淆矩阵热力图
# ============================================================
def plot_confusion_matrix(
    results: dict,
    dataset_name: str = "",
    save: bool = True,
):
    """
    绘制混淆矩阵热力图。

    Args:
        results: evaluate() 返回的 dict (包含 confusion_matrix)
        dataset_name: 数据集名称
    """
    cm = results["confusion_matrix"].cpu().numpy()
    num_classes = cm.shape[0]

    # 归一化为行百分比
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_normalized, cmap="Blues", vmin=0, vmax=1)

    # 在每个单元格中标注数值
    for i in range(num_classes):
        for j in range(num_classes):
            if cm_normalized[i, j] > 0.5:
                color = "white"
            else:
                color = "black"
            text = f"{cm_normalized[i, j]:.2f}"
            if cm[i, j] > 0:
                text += f"\n({cm[i, j]})"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels([str(i) for i in range(num_classes)])
    ax.set_yticklabels([str(i) for i in range(num_classes)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix - {dataset_name}\n(accuracy: {results['accuracy']:.2f}%)")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save:
        filename = f"confusion_matrix_{dataset_name}.png"
        filepath = os.path.join(FIGURE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] 混淆矩阵已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 4. 卷积核可视化
# ============================================================
def plot_conv_filters(
    target_net: torch.nn.Module,
    mapping_net: torch.nn.Module,
    z: torch.Tensor,
    dataset_name: str = "",
    save: bool = True,
):
    """
    可视化目标网络的卷积核（第一层 conv1 的权重）。

    Args:
        target_net: 目标网络
        mapping_net: 映射网络
        z: 隐向量
        dataset_name: 数据集名称
    """
    # 生成参数
    target_net.eval()
    mapping_net.eval()
    with torch.no_grad():
        theta_flat, _ = mapping_net(z)
        target_net.update_parameters(theta_flat)

    # 提取 conv1 权重: (6, 1, 5, 5)
    conv1_weight = target_net.conv1.weight.data.cpu().numpy()

    num_filters = conv1_weight.shape[0]
    cols = 6
    rows = 1

    fig, axes = plt.subplots(rows, cols, figsize=(12, 3))
    vmin, vmax = conv1_weight.min(), conv1_weight.max()

    for i in range(num_filters):
        ax = axes[i]
        kernel = conv1_weight[i, 0, :, :]  # (5, 5) - 取第一个输入通道
        im = ax.imshow(kernel, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(f"Filter {i}", fontsize=9)
        ax.axis("off")

    plt.suptitle(f"Conv1 Filters (generated by mapping network) - {dataset_name}",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    if save:
        filename = f"conv_filters_{dataset_name}.png"
        filepath = os.path.join(FIGURE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] 卷积核图已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 5. 参数分布直方图
# ============================================================
def plot_parameter_distribution(
    target_net: torch.nn.Module,
    mapping_net: torch.nn.Module,
    z: torch.Tensor,
    dataset_name: str = "",
    save: bool = True,
):
    """
    绘制目标网络参数的分布直方图（按层分组）。

    Args:
        target_net: 目标网络
        mapping_net: 映射网络
        z: 隐向量
        dataset_name: 数据集名称
    """
    target_net.eval()
    mapping_net.eval()
    with torch.no_grad():
        theta_flat, _ = mapping_net(z)
        target_net.update_parameters(theta_flat)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    layer_names = ["conv1", "conv2", "fc1", "fc2", "fc3"]
    for idx, name in enumerate(layer_names):
        ax = axes[idx]
        module = getattr(target_net, name)
        weights = module.weight.data.cpu().numpy().flatten()

        ax.hist(weights, bins=60, color="#4C72B0", edgecolor="white",
                alpha=0.8, density=True)
        ax.axvline(x=0, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{name}  (shape: {list(module.weight.shape)})")
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Density")
        ax.grid(axis="y", alpha=0.2)

    # 隐藏多余的子图
    axes[5].axis("off")

    plt.suptitle(f"Parameter Distribution - {dataset_name}", fontsize=13)
    plt.tight_layout()
    if save:
        filename = f"param_distribution_{dataset_name}.png"
        filepath = os.path.join(FIGURE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] 参数分布图已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 6. λ 系数演化曲线
# ============================================================
def plot_lambda_evolution(
    history: List[dict],
    dataset_name: str = "",
    save: bool = True,
):
    """
    绘制三个可训练 λ 系数在训练过程中的演化。

    Args:
        history: 训练历史记录
        dataset_name: 数据集名称
    """
    epochs = [h["epoch"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, [h["lambda_stab"] for h in history], "r-o", markersize=5,
            label="λ_stability")
    ax.plot(epochs, [h["lambda_smooth"] for h in history], "g-s", markersize=5,
            label="λ_smooth")
    ax.plot(epochs, [h["lambda_align"] for h in history], "m-^", markersize=5,
            label="λ_alignment")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("λ value")
    ax.set_title(f"Trainable λ Evolution - {dataset_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    if save:
        filename = f"lambda_evolution_{dataset_name}.png"
        filepath = os.path.join(FIGURE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight")
        print(f"[可视化] λ演化图已保存: {filepath}")
    plt.close(fig)


# ============================================================
# 汇总：生成所有可视化
# ============================================================
def generate_all_visualizations(
    history: List[dict],
    test_results: dict,
    target_net: torch.nn.Module,
    mapping_net: torch.nn.Module,
    z: torch.Tensor,
    dataset_name: str,
):
    """为单个数据集生成全部可视化图表。"""
    print(f"\n--- 生成 {dataset_name} 可视化图表 ---")
    plot_training_curves(history, dataset_name)
    plot_confusion_matrix(test_results, dataset_name)
    plot_conv_filters(target_net, mapping_net, z, dataset_name)
    plot_parameter_distribution(target_net, mapping_net, z, dataset_name)
    plot_lambda_evolution(history, dataset_name)
    print(f"--- {dataset_name} 可视化完成 ---\n")
