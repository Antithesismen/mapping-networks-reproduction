"""mapping_net 环境检查脚本

用法:
    conda activate mapping_net
    python check_env.py
"""

import sys
import platform


def check():
    all_ok = True
    results = {}

    def _ok(name, version=None):
        if version:
            print(f"  ✅ {name}: {version}")
        else:
            print(f"  ✅ {name}")
        results[name] = True

    def _fail(name, msg=""):
        nonlocal all_ok
        all_ok = False
        print(f"  ❌ {name}: {msg}")
        results[name] = False

    # =============================================
    print("=" * 50)
    print("mapping_net 环境检查")
    print("=" * 50)
    print()

    # Python
    print("[1] Python:")
    py_ver = sys.version.split()[0]
    if sys.version_info >= (3, 10) and sys.version_info < (3, 12):
        _ok("Python", py_ver)
    else:
        _fail("Python", f"需要 3.10.x，当前 {py_ver}")

    # PyTorch
    print("[2] PyTorch:")
    try:
        import torch
        _ok("torch", torch.__version__)
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            _ok("CUDA", f"可用 (v{torch.version.cuda})")
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "N/A"
            _ok("GPU", f"{gpu_name} (x{gpu_count})")
        else:
            _fail("CUDA", "不可用")
    except Exception as e:
        _fail("torch", str(e))
        _fail("CUDA", "torch 加载失败")

    # torchvision
    print("[3] torchvision:")
    try:
        import torchvision
        _ok("torchvision", torchvision.__version__)
    except Exception as e:
        _fail("torchvision", str(e))

    # matplotlib
    print("[4] matplotlib:")
    try:
        import matplotlib
        _ok("matplotlib", matplotlib.__version__)
    except Exception as e:
        _fail("matplotlib", str(e))

    # numpy
    print("[5] numpy:")
    try:
        import numpy as np
        _ok("numpy", np.__version__)
    except Exception as e:
        _fail("numpy", str(e))

    # 系统信息
    print("[6] 系统:")
    _ok("OS", f"{platform.system()} {platform.release()}")
    _ok("Arch", platform.machine())

    # =============================================
    print()
    print("=" * 50)
    if all_ok:
        print("✅ 所有检查通过，环境就绪！")
    else:
        print("❌ 存在问题，请检查上述报错项")
    print("=" * 50)

    return all_ok


if __name__ == "__main__":
    ok = check()
    sys.exit(0 if ok else 1)
