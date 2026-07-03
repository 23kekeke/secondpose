from pathlib import Path
import torch

repo = Path.home() / "interm/zzm/SecondPose/pretrained/dinov2/hub/facebookresearch_dinov2_main"
weight = Path.home() / "interm/zzm/SecondPose/pretrained/dinov2/checkpoints/dinov2_vits14_pretrain.pth"

assert repo.exists(), f"找不到 DINOv2 代码目录：{repo}"
assert weight.exists(), f"找不到 DINOv2 权重：{weight}"

# 从本地 DINOv2 源码创建模型，pretrained=False 避免联网下载
model = torch.hub.load(
    str(repo),
    "dinov2_vits14",
    source="local",
    pretrained=False,
)

# 手动加载本地权重
state_dict = torch.load(weight, map_location="cpu")
message = model.load_state_dict(state_dict, strict=False)

model = model.cuda().eval()

x = torch.randn(1, 3, 224, 224, device="cuda")
with torch.no_grad():
    y = model(x)

print("DINOv2 local load: OK")
print("Weight:", weight)
print("Missing keys:", len(message.missing_keys))
print("Unexpected keys:", len(message.unexpected_keys))
print("Output shape:", tuple(y.shape))
print("GPU:", torch.cuda.get_device_name(0))
