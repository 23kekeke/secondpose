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

metrics = [
    ("loss", "Total Loss", "#d62728"),
    ("vp_loss", "VP Loss", "#1f77b4"),
    ("ip_loss", "IP Loss", "#2ca02c"),
    ("residual_angle_loss", "Residual Angle Loss", "#9467bd"),
    ("5d_loss", "5D Loss", "#ff7f0e"),
    ("lr", "Learning Rate", "#17becf"),
]

window = 1000

for key, title, color in metrics:
    values = np.array([x[key] for x in rows])

    trend = np.array([
        np.median(values[max(0, i - window + 1):i + 1])
        for i in range(len(values))
    ])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(20, 8),
        gridspec_kw={"width_ratios": [1, 1.3]}
    )

    # 左图：完整训练曲线
    axes[0].plot(
        steps,
        values,
        color=color,
        linewidth=0.8,
        alpha=0.5,
        label="Raw batch value"
    )

    axes[0].plot(
        steps,
        trend,
        color="black",
        linewidth=2.8,
        label=f"Trend ({window} batches median)"
    )

    axes[0].set_title(f"{title} - Full Training", fontsize=15)
    axes[0].set_xlabel("Global Step")
    axes[0].set_ylabel(title)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 右图：后期局部放大
    axes[1].plot(
        steps,
        values,
        color=color,
        linewidth=0.9,
        alpha=0.55,
        label="Raw batch value"
    )

    axes[1].plot(
        steps,
        trend,
        color="black",
        linewidth=2.8,
        label=f"Trend ({window} batches median)"
    )

    # 只显示最后 40% 的训练过程
    zoom_start = int(len(steps) * 0.6)
    axes[1].set_xlim(steps[zoom_start], steps[-1])

    recent_values = values[zoom_start:]
    recent_trend = trend[zoom_start:]

    ymin = min(recent_values.min(), recent_trend.min())
    ymax = max(recent_values.max(), recent_trend.max())

    margin = max((ymax - ymin) * 0.15, 1e-6)

    axes[1].set_ylim(
        max(0, ymin - margin),
        ymax + margin
    )

    axes[1].set_title(f"{title} - Final 40% Zoomed", fontsize=15)
    axes[1].set_xlabel("Global Step")
    axes[1].set_ylabel(title)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(
        f"VI_Net_geodino {title}",
        fontsize=19
    )

    plt.tight_layout()

    out_png = log_file.parent / f"{key}_batch_curve.png"

    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"{title} 曲线已保存到: {out_png}")