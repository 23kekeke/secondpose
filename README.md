# SecondPose

Code for "SecondPose: SE(3)-Consistent Dual-Stream Feature Fusion for Category-Level Pose Estimation", Preprint. [[Arxiv](https://arxiv.org/abs/2311.11125)]




## Requirements
The code has been tested with
- python 3.9
- pytorch 1.13.0
- CUDA 11.6

Other dependencies:

```
requirements.txt
```

Setup env:

```
conda create -n secondpose python=3.9
pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu116
cd lib/pointnet2/
pip install .
cd ../sphericalmap_utils/
pip install .
cd ../../
pip install -r requirements.txt
pip install open3d
```

## Data Processing

1. Please refer to the work of [Self-DPDN](https://github.com/JiehongLin/Self-DPDN).
2. run data_preprocess.py


## Network Training


Train SecondPose for rotation estimation:

```
python train_geodino.py --gpus 0 --mod r
```

Train the network of [pointnet++](https://github.com/charlesq34/pointnet2) for translation and size estimation:

```
python train.py --gpus 0  --mod ts 
```


## Evaluation

To test the model, please run:

```
python test_geodino.py --gpus 0 --test_epoch [YOUR EPOCH]
```

## Model Checkpoints

https://drive.google.com/file/d/1IafKC84XstivhUkm-4rF15KsSHaeBbic/view?usp=sharing

## Acknowledgements

Our implementation leverages the code from [VI-Net](https://github.com/JiehongLin/VI-Net), 

## License
Our code is released under MIT License (see LICENSE file for details).

## Contact
`yamei.chen@tum.de`

## 验证cuda和gpu能正常运行
```
conda activate secondpose5090
cd ~/interm/zzm/SecondPose
python verify_cuda_gpu.py
```
## 每次修改代码后的标准上传流程
```
cd ~/interm/zzm/SecondPose
git status
git add -A
git status
git diff --cached --stat
git commit -m "fix: 描述本次修改内容"
git push
#先进入项目目录/查看本次修改了什么：/把修改加入暂存区：/再次检查准备上传的内容：/确认没有误加入数据集、模型权重、日志等大文件后，提交：/上传到 GitHub：
````

## 训练终端

- Ctrl+C 中断后直接用 --checkpoint_epoch 接续。假设你第 5 轮中断了（epoch_5.pth 已保存）：

**平移分支续训**
```bash
cd ~/interm/zzm/SecondPose
python train.py --gpus 0 --mod ts --checkpoint_epoch 2
```
**旋转分支续训**
```bash
cd ~/interm/zzm/SecondPose
python train_geodino.py --gpus 0 --mod r --checkpoint_epoch 32
```
- 它会从 epoch_5.pth 恢复模型权重、optimizer 状态、scheduler 状态，然后从第 6 轮接着跑。

### 数据可视化
```bash
pip install tensorboard
tensorboard --logdir log/REAL275 --port 6007
```

### tmux保护
```
tmux new -s secondpose_r #创建一个叫secondpose_r的tmux
tmux display-message -p '#S' #当前所在的 tmux 名字
ctrl b +D  #退出当前 tmux，但不停训练，回到普通终端
tmux attach -t secondpose_ts #回到ts的tmux
tmux ls #查看所有tmux
tmux attach -t secondpose_r #进入已有tmux
tmux kill-session -t secondpose_r #杀死
```

### 实时查看gpu和cpu使用率
```
watch -n 1 nvidia-smi #gpu
top #cpu
```

### TS 分支（平移+尺寸） — `log/REAL275/PN2/`

| 图表名 | 含义 | 正常趋势 |
|--------|------|---------|
| `train_loss` | 总损失 = `t` × 1.0 + `s` × 1.0 | 持续下降 |
| `train_t` | 平移 L1 loss：预测 3D 平移 vs 真值 | 持续下降 |
| `train_s` | 尺寸 L1 loss：预测 3D 尺寸 vs 真值 | 持续下降 |
| `train_lr` | 学习率（WarmupCosineLR） | 先升后降，峰值接近 0.001 |
| `train_T_data` | 数据加载耗时（秒/batch） | 稳定 ~0.05-0.1 |
| `train_T_forward` | 前向传播耗时（秒/batch） | 稳定 ~0.02 |
| `train_T_backward` | 反向传播耗时（秒/batch） | 稳定 ~0.03 |

### R 分支（旋转） — `log/REAL275/VI_Net_geodino/`

| 图表名 | 含义 | 正常趋势 |
|--------|------|---------|
| `train_loss` | 总损失 = 100 × `vp_loss` + `ip_loss` | 持续下降 |
| `train_vp_loss` | 视角损失（rho + phi 球面 bin focal loss） | 持续下降 |
| `train_ip_loss` | 面内旋转 L1 loss（6D 旋转表示） | 持续下降 |
| `train_rho_acc` | rho 角度分类准确率 (%) | 上升→接近 100% |
| `train_phi_acc` | phi 角度分类准确率 (%) | 上升→接近 100% |
| `train_residual_angle_loss` | 平均旋转残差角度 | 下降 |
| `train_5d_loss` | 旋转误差 < 5° 的占比 | 上升→接近 1.0 |
| `train_lr` | 学习率 | 先升后降 |
| `train_T_data` / `T_forward` / `T_backward` | 耗时（同上表） | 稳定 |
