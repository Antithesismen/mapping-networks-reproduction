"""
配置文件 —— 所有超参数集中管理。

P0-P2 修复版 (见 ../diagnosis_gap_and_plan.md):
  P0  TargetCNN.update_parameters: 块内去均值归一化 + 可训练 γ (Kaiming 初始化)
  P1  W_GAIN=10 把 tanh 推入非线性区; α 随约束 α ≪ W_GAIN/√(d·P)≈1.5e-3 提到 1e-3
  P2  cosine 退火 + 更长训练 (40 epochs), lr(z) 0.03→0.01

α 与其他参数的关系（核心约束）:
  ‖z‖² ≈ d,  std(Wz 分量) ≈ W_GAIN·√(d/P),  α 偏移 ≈ α·d
  约束: α·d ≲ W_GAIN·√(d/P)  →  α ≲ W_GAIN/√(d·P)
"""
import torch
import os

# ==========================================
# 路径
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGURE_DIR = os.path.join(BASE_DIR, "figures")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================
# 设备
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 网络结构
# ==========================================
# 隐向量维度 (目标 CNN 总参数 P=44,426, d/P=2.3%)
D_LATENT = 1024

# ==========================================
# 复现模式开关 (见 REPRODUCTION_NOTES.md)
#   True  = 修复模式 (默认): P0 归一化 + P1 (W×10, α=1e-3) + P2, 结果可复现
#   False = 论文字面模式: W_GAIN=1, α=5e-5, θ̂ 直接切片;
#           用于对照验证诊断结论 (tanh 线性区 + DC 爆炸), 预期大幅欠拟合
# ==========================================
FIXED_MODE = True
if FIXED_MODE:
    W_GAIN = 10.0       # P1: 预激活 std=W_GAIN·√(d/P)≈1.5, ~70% 单元入非线性区
    ALPHA = 0.001       # 权重调制系数 α (公式 20), 约束 α ≲ W_GAIN/√(d·P) ≈ 1.5e-3
    NORM_ENABLED = True
else:
    W_GAIN = 1.0
    ALPHA = 0.00005
    NORM_ENABLED = False

# ==========================================
# 训练
# ==========================================
EPOCHS = 40                     # P2: 20 → 40
BATCH_SIZE = 64
LEARNING_RATE = 0.01            # P2: z 的学习率, 0.03 → 0.01
USE_COSINE = True               # P2: cosine 退火

# λ 参数 (可训练，但学习率远小于 z)
INIT_LAMBDA_STABILITY = -2.25  # softplus(-2.25) ≈ 0.1
INIT_LAMBDA_SMOOTH   = -2.25
INIT_LAMBDA_ALIGN    = -2.25
LAMBDA_LR_RATIO = 0.0001       # λ_lr = LR * 此值, 必须远小于 1

# ==========================================
# 损失
# ==========================================
SIGMA = 0.001                  # 稳定/平滑损失的噪声扰动幅度

# ==========================================
# 数据
# ==========================================
DATASETS = ["MNIST", "FashionMNIST"]
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# ==========================================
# 可视化
# ==========================================
import matplotlib
matplotlib.use("Agg")
