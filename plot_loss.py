import re
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

log_file = Path(
    "/home/ubuntu/interm/zzm/SecondPose/log/REAL275/VI_Net_geodino/training_logger.log"
)

pattern = re.compile(
    r"\[(\d+)/\d+\]\[(\d+)/\d+\]\[(\d+)\]\s+Train\s+-\s+"
    r"loss:\s*([0-9.eE+-]+)\s+"
    r"vp_loss:\s*([0-9.eE+-]+)\s+"
    r"ip_loss:\s*([0-9.eE+-]+)\s+"
    r"rho_acc:\s*([0-9.eE+-]+)\s+"
    r"phi_acc:\s*([0-9.eE+-]+)\s+"
    r"residual_angle_loss:\s*([0-9.eE+-]+)\s+"
    r"5d_loss:\s*([0-9.eE+-]+)\s+"
    r"lr:\s*([0-9.eE+-]+)"
)

# key 使用 global_step，重复 step 只保留第一次出现的记录
records = {}

with log_file.open("r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        match = pattern.search(line)

        if not match:
            continue

        epoch = int(match.group(1))
        batch = int(match.group(2))
        global_step = int(match.group(3))

        if global_step in records:
            continue

        records[global_step] = {
            "epoch": epoch,
            "batch": batch,
            "global_step": global_step,
            "loss": float(match.group(4)),
            "vp_loss": float(match.group(5)),
            "ip_loss": float(match.group(6)),
            "rho_acc": float(match.group(7)),
            "phi_acc": float(match.group(8)),
            "residual_angle_loss": float(match.group(9)),
            "5d_loss": float(match.group(10)),
            "lr": float(match.group(11)),
        }

rows = [records[k] for k in sorted(records)]

if not rows:
    raise RuntimeError("No batch loss found. Please check the log format.")


steps = np.array([x["global_step"] for x in rows])
losses = np.array([x["loss"] for x in rows])

# 移动中位数只用于显示趋势，不改变原始 batch loss
window = 1000

trend = np.array([
    np.median(losses[max(0, i - window + 1):i + 1])
    for i in range(len(losses))
])

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 7),
    gridspec_kw={"width_ratios": [1, 1.3]}
)

# 左图：完整范围
axes[0].plot(
    steps,
    losses,
    color="#1f4e79",
    linewidth=0.7,
    alpha=0.45,
    label="Raw batch loss"
)

axes[0].plot(
    steps,
    trend,
    color="#d62728",
    linewidth=2.5,
    label=f"Trend ({window} batches median)"
)

axes[0].set_title("Full Training Loss")
axes[0].set_xlabel("Global Step")
axes[0].set_ylabel("Batch Loss")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# 右图：放大后期低 loss 区域
axes[1].plot(
    steps,
    losses,
    color="#1f4e79",
    linewidth=0.8,
    alpha=0.45,
    label="Raw batch loss"
)

axes[1].plot(
    steps,
    trend,
    color="#d62728",
    linewidth=2.5,
    label=f"Trend ({window} batches median)"
)

axes[1].set_ylim(0, 1.2)
axes[1].set_title("Zoomed Loss Trend")
axes[1].set_xlabel("Global Step")
axes[1].set_ylabel("Batch Loss")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.suptitle("VI_Net_geodino Batch Loss", fontsize=16)
plt.tight_layout()

out_png = log_file.parent / "clean_batch_loss.png"
plt.savefig(out_png, dpi=250, bbox_inches="tight")
plt.close()

print(f"曲线图片已保存到: {out_png}")