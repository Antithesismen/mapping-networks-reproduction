"""
快速诊断 —— 验证当前架构的梯度流通。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.insert(0, ".")

from config import D_LATENT, ALPHA, W_GAIN
from models import TargetCNN, MappingNetwork


def test():
    d = D_LATENT
    batch_size = 64

    target_net = TargetCNN()
    mapping_net = MappingNetwork(d=d, P=target_net.total_params, alpha=ALPHA, w_gain=W_GAIN)
    z = nn.Parameter(torch.randn(d), requires_grad=True)

    data = torch.randn(batch_size, 1, 28, 28) * 0.5
    target = torch.randint(0, 10, (batch_size,))

    print("=" * 60)
    print(f"Diagnostic: d={d}, P={target_net.total_params:,}, alpha={ALPHA}, w_gain={W_GAIN}")
    print(f"W_fixed: {list(mapping_net.W_fixed.shape)} [frozen]")
    print(f"b_fixed:       {list(mapping_net.b_fixed.shape)} [frozen, N(0,0.1)]")
    print(f"activation: 6*tanh(x/3)")
    print(f"Trainable: only z ({d:,}) + lambda x3, compression ~{target_net.total_params//d}x")
    print("=" * 60)

    target_net.train()
    theta_flat, _ = mapping_net(z)
    print(f"\ntheta_flat: min={theta_flat.min().item():.4f} max={theta_flat.max().item():.4f} "
          f"mean={theta_flat.mean().item():.4f} std={theta_flat.std().item():.4f}")

    target_net.update_parameters(theta_flat)
    for name in ['conv1', 'conv2', 'fc1', 'fc3']:
        w = getattr(target_net, name).weight.data
        print(f"  {name}.weight: mean={w.mean():+.4f} std={w.std():.4f}")

    output = target_net(data)
    print(f"\nLogits: min={output.min().item():.2f} max={output.max().item():.2f} "
          f"std={output.std().item():.2f}")

    loss = F.cross_entropy(output, target)
    ln10 = torch.log(torch.tensor(10.0)).item()
    print(f"CE Loss: {loss.item():.4f}  (random baseline: {ln10:.4f})")

    mapping_net.zero_grad()
    if z.grad is not None:
        z.grad.zero_()
    loss.backward()

    gz = z.grad.norm().item() if z.grad is not None else 0
    print(f"||dL/dz|| = {gz:.4f}  {'OK' if gz > 1e-6 else 'ZERO!'}")

    # Single step
    print(f"\nSingle step (lr=0.01):")
    with torch.no_grad():
        z -= 0.01 * z.grad
    theta_flat2, _ = mapping_net(z)
    target_net.update_parameters(theta_flat2)
    loss2 = F.cross_entropy(target_net(data), target)
    ok = "OK" if loss2 < loss else "FAIL"
    print(f"  {loss.item():.4f} -> {loss2.item():.4f}  {ok}")

    # 20-step quick train (only z)
    print(f"\n20-step quick train (Adam, lr=0.01, z only):")
    z3 = nn.Parameter(torch.randn(d), requires_grad=True)
    opt = torch.optim.Adam([z3], lr=0.01)
    for step in range(20):
        theta_f, _ = mapping_net.W_fixed + mapping_net.alpha * z3, None
        theta_f = 6.0 * torch.tanh(((mapping_net.W_fixed + mapping_net.alpha * z3) @ z3 + mapping_net.b_fixed) / 3.0)
        target_net.update_parameters(theta_f)
        out = target_net(data)
        l = F.cross_entropy(out, target)
        opt.zero_grad()
        l.backward()
        opt.step()
        if step % 5 == 0 or step == 19:
            acc = (out.argmax(1) == target).float().mean().item() * 100
            print(f"  Step {step:2d}: Loss={l.item():.4f} Acc={acc:5.1f}%")

    print(f"\n{'=' * 60}")
    print("Done")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    test()
