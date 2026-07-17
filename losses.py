"""
损失函数模块 —— 实现论文中的四个损失分量及总映射损失。

损失分量:
  L_task      (公式 27): 交叉熵分类损失
  L_stability (公式 28): 隐向量扰动下的输出稳定性
  L_smooth    (公式 29): 参数空间平滑性（一阶扰动近似）
  L_align     (公式 30): 隐向量与调制权重的对齐

总损失 (公式 26):
  L_map = L_task + λ_stab·L_stab + λ_smooth·L_smooth + λ_align·L_align

关键修复:
  1. λ 通过 softplus 确保始终为正，防止优化器将 λ 驱向 -∞
  2. L_smooth 改用一阶扰动近似（∥θ(z+ε)-θ(z)∥²），无需二阶自动微分
  3. 配合 GELU 激活函数，所有损失分量都能提供有效梯度
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# L_task：任务损失（交叉熵）
# ============================================================
def compute_task_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    公式 27: 标准的交叉熵分类损失。

    Args:
        output: 模型输出 logits, shape (B, num_classes)
        target: 真实标签, shape (B,)

    Returns:
        scalar loss
    """
    return F.cross_entropy(output, target)


# ============================================================
# L_stability：输出稳定性损失
# ============================================================
def compute_stability_loss(
    target_net: nn.Module,
    mapping_net: nn.Module,
    z: torch.Tensor,
    data: torch.Tensor,
    sigma: float = 0.001,
) -> torch.Tensor:
    """
    公式 28: 对隐向量 z 施加微小扰动 ε ~ N(0, σ²)，衡量模型输出的变化。

    L_stab = E_ε[ || f(x; θ(z+ε)) - f(x; θ(z)) ||² ]

    步骤:
      1. 保存当前 θ(z) 对应的输出
      2. 生成扰动 z_pert = z + ε，生成 θ(z_pert) 并计算输出
      3. 恢复原始参数 θ(z)
      4. 计算两个输出之间的 L2 距离平方的均值

    Args:
        target_net: 目标网络（参数会被临时替换）
        mapping_net: 映射网络
        z: 隐向量 (d,)
        data: 输入数据 (B, C, H, W)
        sigma: 扰动标准差

    Returns:
        scalar loss
    """
    # 1. 原始输出
    theta_flat, _ = mapping_net(z)
    target_net.update_parameters(theta_flat)
    output = target_net(data)

    # 2. 扰动后输出
    epsilon = torch.randn_like(z) * sigma
    z_pert = z + epsilon
    theta_pert, _ = mapping_net(z_pert)
    target_net.update_parameters(theta_pert)
    output_pert = target_net(data)

    # 3. 恢复原始参数（确保后续 backward 时目标网络持有正确的参数）
    target_net.update_parameters(theta_flat)

    # 4. 计算 L2 距离平方的均值
    loss_stability = torch.mean(torch.norm(output_pert - output, p=2, dim=1) ** 2)
    return loss_stability


# ============================================================
# L_smooth：参数空间平滑性损失（已重写为一阶扰动近似）
# ============================================================
def compute_smoothness_loss(
    mapping_net: nn.Module,
    z: torch.Tensor,
    sigma: float = 0.001,
) -> torch.Tensor:
    """
    公式 29 的实用重写: 惩罚映射 θ(z) 对 z 变化的敏感度。

    原始定义: L_smooth = || ∂θ/∂z ||²_F

    修复说明:
      - 原始 Hutchinson 迹估计器需要 autograd.grad(..., create_graph=True)，
        即二阶自动微分。经过 ReLU 时二阶导数为零，无法回传有效梯度。
      - 即使改用 GELU，二阶微分计算开销极大且数值不稳定。

      - 此处改用一阶扰动近似:
          L_smooth = E_ε[ ||θ(z+ε) - θ(z)||² ] / σ²

        对于小 σ，这个期望值 ≈ ||∂θ/∂z||²_F（泰勒一阶展开）,
        且只需一阶自动微分，完全避免了二阶梯度问题。

    Args:
        mapping_net: 映射网络
        z: 隐向量, shape (d,)
        sigma: 扰动标准差

    Returns:
        scalar loss (≈ ||∂θ/∂z||²_F)
    """
    # 生成 z 对应的参数
    theta_flat, _ = mapping_net(z)

    # 扰动 z，生成对应的参数
    noise = torch.randn_like(z) * sigma
    theta_pert, _ = mapping_net(z + noise)

    # 参数空间 L2 距离平方的均值，除以 σ² 缩放回 Jacobian Frobenius 范数量级
    loss_smooth = torch.mean((theta_pert - theta_flat) ** 2) / (sigma ** 2)
    return loss_smooth


# ============================================================
# L_align：对齐损失
# ============================================================
def compute_alignment_loss(
    W_modulated: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """
    公式 30: 鼓励隐向量 z 与调制后权重 W_modulated 的行均值方向一致。

    W_modulated 是论文 W (d × P) 的转置，即 (P, d)。
    先转置回 (d, P) 再取 dim=1 行均值，对应论文的 "row wise mean"。

    L_align = 1 - cos(z, row_mean(W_modulated^T))

    Args:
        W_modulated: 调制后权重矩阵, shape (P, d) (论文 W 的转置)
        z: 隐向量, shape (d,)

    Returns:
        scalar loss
    """
    mean_W = torch.mean(W_modulated.T, dim=1)  # (d, P).mean(dim=1) → (d,)  论文 row wise mean
    cos_sim = torch.cosine_similarity(z, mean_W, dim=0)
    loss_alignment = 1.0 - cos_sim
    return loss_alignment


# ============================================================
# 总映射损失
# ============================================================
def compute_total_loss(
    target_net: nn.Module,
    mapping_net: nn.Module,
    z: torch.Tensor,
    data: torch.Tensor,
    target: torch.Tensor,
    lambda_stab_raw: torch.Tensor,    # 原始 λ（可为任意实数）
    lambda_smooth_raw: torch.Tensor,
    lambda_align_raw: torch.Tensor,
    sigma: float = 0.001,
) -> tuple:
    """
    公式 26: 组合所有损失分量为总映射损失。

    L_map = L_task
          + softplus(λ_stab_raw)  · L_stab
          + softplus(λ_smooth_raw) · L_smooth
          + softplus(λ_align_raw)  · L_align

    关键修复:
      λ = softplus(λ_raw) + 0.01 确保权重始终 ≥ 0.01，不会衰减到零。
      λ_raw 可训练、可为负，但有效 λ 恒 > 0。

    Returns:
        loss_map:       总损失 (scalar)
        loss_task:      任务损失 (scalar, 用于日志)
        loss_stability: 稳定性损失 (scalar)
        loss_smooth:    平滑性损失 (scalar)
        loss_alignment: 对齐损失 (scalar)
        output:         模型输出 logits (用于计算准确率)
    """
    # ---- 将原始 λ 映射为正数，加下限防衰减到 0 ----
    lambda_stab   = F.softplus(lambda_stab_raw)   + 0.01
    lambda_smooth = F.softplus(lambda_smooth_raw) + 0.01
    lambda_align  = F.softplus(lambda_align_raw)  + 0.01

    # ---- 生成目标网络参数 ----
    theta_flat, W_modulated = mapping_net(z)
    target_net.update_parameters(theta_flat)
    output = target_net(data)

    # ---- L_task ----
    loss_task = compute_task_loss(output, target)

    # ---- L_stability (输出空间) ----
    loss_stability = compute_stability_loss(
        target_net, mapping_net, z, data, sigma
    )

    # ---- L_smooth (参数空间，一阶扰动近似) ----
    loss_smooth = compute_smoothness_loss(mapping_net, z, sigma)

    # ---- L_align ----
    loss_alignment = compute_alignment_loss(W_modulated, z)

    # ---- 总损失 (公式 26) ----
    loss_map = (
        loss_task
        + lambda_stab * loss_stability
        + lambda_smooth * loss_smooth
        + lambda_align * loss_alignment
    )

    return (
        loss_map,
        loss_task,
        loss_stability,
        loss_smooth,
        loss_alignment,
        output,
        lambda_stab.detach(),     # 返回有效 λ 值用于日志
        lambda_smooth.detach(),
        lambda_align.detach(),
    )
