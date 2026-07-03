import os
import sys
import time
import subprocess

import torch


def fail(message: str) -> None:
    print(f"\n[FAIL] {message}")
    sys.exit(1)


def show_cmd(command: list[str]) -> None:
    try:
        result = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
        )
        print(f"\n$ {' '.join(command)}")
        print(result.stdout.strip() or result.stderr.strip())
    except Exception as exc:
        print(f"\n$ {' '.join(command)}")
        print(f"无法执行：{exc}")


print("=" * 60)
print("SecondPose CUDA / GPU 环境验证")
print("=" * 60)

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA: {torch.version.cuda}")
print(f"CUDA_HOME: {os.environ.get('CUDA_HOME', '未设置')}")
print(f"TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST', '未设置')}")

show_cmd(["which", "nvcc"])
show_cmd(["nvcc", "--version"])

if not torch.cuda.is_available():
    fail("PyTorch 无法使用 CUDA。")

device = torch.device("cuda:0")
print(f"\nGPU: {torch.cuda.get_device_name(0)}")
print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")

# 实际 GPU 矩阵运算验证
torch.cuda.empty_cache()
torch.cuda.synchronize()

a = torch.randn((4096, 4096), device=device)
b = torch.randn((4096, 4096), device=device)

# 预热
for _ in range(3):
    _ = a @ b
torch.cuda.synchronize()

start = time.perf_counter()
c = a @ b
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

if not torch.isfinite(c).all():
    fail("GPU 矩阵计算结果出现 NaN 或 Inf。")

print(f"\nGPU matmul: OK")
print(f"4096×4096 FP32 matmul time: {elapsed:.4f} s")
print(f"Allocated memory: {torch.cuda.memory_allocated() / 1024**2:.1f} MiB")
print(f"Peak allocated memory: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")

# SecondPose 两个 CUDA 扩展导入验证
try:
    import pointnet2._ext
    print("\npointnet2._ext: OK")
except Exception as exc:
    fail(f"pointnet2._ext 导入失败：{exc}")

try:
    import spherical._ext
    print("spherical._ext: OK")
except Exception as exc:
    fail(f"spherical._ext 导入失败：{exc}")

print("\n" + "=" * 60)
print("[PASS] CUDA、RTX 5090 与 SecondPose CUDA 扩展均可正常使用。")
print("=" * 60)
