"""
映射网络 (Mapping Network) —— z → θ̂。

设计选择:
  - W: 正交初始化 × w_gain, 冻结
      正交方向保持不变, 增益把预激活 std 从 √(d/P)≈0.15 推到 ~1.5,
      使约 70% 单元进入 tanh 非线性区 (修复: 原配置非线性度≈0.003, 映射退化为随机线性投影)
  - b: N(0,0.1), 冻结
  - α: 调制系数 (论文 Eq.20)。w_gain=10 时约束 α ≪ w_gain/√(d·P) ≈ 1.5e-3
  - 激活: 6·tanh(x/3) (输出 ~[-6,6], 值域 6× 于标准 tanh)
"""
import torch
import torch.nn as nn


class MappingNetwork(nn.Module):

    def __init__(self, d: int, P: int, alpha: float = 0.001, w_gain: float = 10.0):
        super(MappingNetwork, self).__init__()
        self.d = d
        self.P = P
        self.alpha = alpha
        self.w_gain = w_gain

        # W: 正交 × 增益, 冻结 (P1)
        self.W_fixed = nn.Parameter(torch.empty(P, d), requires_grad=False)
        nn.init.orthogonal_(self.W_fixed)
        self.W_fixed.data *= w_gain

        # b_fixed: 固定随机偏置 (N(0,0.1)), 冻结，非训练参数
        # 仅提供投影多样性，目标网络各层偏置由 z 通过 θ̂ 切片编码
        b_init = torch.randn(P) * 0.1
        self.b_fixed = nn.Parameter(b_init, requires_grad=False)

    def forward(self, z: torch.Tensor):
        W_modulated = self.W_fixed + self.alpha * z          # (P, d)
        theta_flat = 6.0 * torch.tanh((W_modulated @ z + self.b_fixed) / 3.0)
        return theta_flat, W_modulated
