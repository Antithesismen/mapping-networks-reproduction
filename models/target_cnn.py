"""
目标网络 —— 标准 LeNet，无 BN。

P0 修复: θ̂ 切片先做【块内去均值归一化】，再乘每层可训练增益 γ。
  - 去均值: 掐断 DC(均值)分量经 ReLU 逐层 ×fan_in 放大的爆炸链
           (原实现初始 logits std≈13,791, softmax 完全饱和)
  - 归一化: 块 std 恒为 1, 把逐层尺度控制权交给 γ_l (z 的全局范数无法逐层配尺度)
  - γ_w 以 Kaiming std √(2/fan_in) 初始化, γ_b 以 0.1 初始化, 均可训练
  - 额外参数仅 2L 个 (本网络 10 个), 压缩比几乎不变
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NORM_ENABLED


class TargetCNN(nn.Module):
    def __init__(self, normalize: bool = None):
        super().__init__()
        # normalize=None → 跟随 config.NORM_ENABLED (True=修复模式, False=论文字面模式)
        self.normalize = NORM_ENABLED if normalize is None else normalize
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1   = nn.Linear(16 * 4 * 4, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

        self.layer_shapes = []
        idx = 0
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                ws = mod.weight.numel()
                bs = mod.bias.numel() if mod.bias is not None else 0
                self.layer_shapes.append(dict(
                    name=name, w_shape=mod.weight.shape,
                    w_size=ws, b_size=bs,
                    start_w=idx, start_b=idx + ws))
                idx += ws + bs
        self.total_params = idx

        # ---- P0: 每层可训练增益 γ (w/b 各一个), Kaiming 初始化 ----
        # 论文字面模式 (normalize=False) 下 γ 恒为 1 且不训练, 退化为直接切片
        self.gains = nn.ParameterDict()
        for info in self.layer_shapes:
            name = info["name"]
            mod = getattr(self, name)
            fan_in = mod.weight.shape[1:].numel()      # conv: C_in*k*k, linear: in_features
            kaiming = math.sqrt(2.0 / fan_in) if self.normalize else 1.0
            self.gains[f"{name}_w"] = nn.Parameter(
                torch.tensor(kaiming), requires_grad=self.normalize)
            self.gains[f"{name}_b"] = nn.Parameter(
                torch.tensor(0.1 if self.normalize else 1.0), requires_grad=self.normalize)

    @staticmethod
    def _normalize(blk: torch.Tensor) -> torch.Tensor:
        """块内去均值 + 归一化 (LayerNorm 式, 可微)。"""
        return (blk - blk.mean()) / (blk.std() + 1e-8)

    def update_parameters(self, theta_flat):
        idx = 0
        for info in self.layer_shapes:
            mod = getattr(self, info["name"])
            name = info["name"]
            if info["w_size"]:
                we = idx + info["w_size"]
                w_blk = theta_flat[idx:we]
                if self.normalize:
                    w_blk = self._normalize(w_blk)
                mod._parameters["weight"] = (w_blk * self.gains[f"{name}_w"]).view(info["w_shape"])
                idx = we
            if info["b_size"]:
                be = idx + info["b_size"]
                b_blk = theta_flat[idx:be]
                if self.normalize:
                    b_blk = self._normalize(b_blk)
                mod._parameters["bias"] = b_blk * self.gains[f"{name}_b"]
                idx = be

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
