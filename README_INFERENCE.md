# SecondPose REAL275 推理与评估说明

本文档记录 SecondPose 在 NOCS REAL275 官方测试集上的推理、评估和可视化流程。当前流程组合两个子网络：

- `PN2_1`：预测平移与尺寸（TS）。
- `VI_Net_geodino`：预测旋转（R）。

目标是使用指定的 TS、R checkpoint，在 REAL275 的 RGB-D 图像和检测 mask 上预测类别级 6D 位姿，并与官方 GT 位姿比较。

## 1. 环境与路径

服务器工程目录：

```text
/home/ubuntu/interm/zzm/SecondPose
```

```bash
conda activate secondpose5090
cd /home/ubuntu/interm/zzm/SecondPose
```

数据和 checkpoint：

```text
数据: /home/ubuntu/interm/hzq/data/NOCS
TS:   /home/ubuntu/interm/hzq/SecondPose/log/REAL275/PN2_1
R:    /home/ubuntu/interm/zzm/SecondPose/log/REAL275/VI_Net_geodino
```

## 2. 测试数据结构

保持以下结构，不要将数据放入 checkpoint 目录：

```text
NOCS/
├── real/test/                                # RGB、Depth、Coord、Mask、Meta
├── obj_models/real_test/                     # REAL275 真实物体模型
├── gts/real_test/                            # 位姿文件，当前版本字段不完整
├── segmentation_results/
│   ├── test_trainedwoMask/                   # 推理使用的预测检测结果
│   └── test_trainedwithMask/                 # 完整官方 GT 字段来源
└── detection/
    ├── REAL275/                              # prepare_real275_test.py 生成
    └── real_test_category_dict.json          # data_preprocess.py 生成
```

两个 segmentation 目录的分工：

| 目录 | 使用字段 | 作用 |
|---|---|---|
| `test_trainedwoMask` | `pred_class_ids`、`pred_bboxes`、`pred_scores`、`pred_mask` | 提供真实推理条件下的检测输入 |
| `test_trainedwithMask` | `gt_class_ids`、`gt_bboxes`、`gt_RTs`、`gt_scales`、`gt_handle_visibility` | 提供完整官方 GT |

不能使用全 1 的 `gt_scales` 做正式 3D IoU，也不能使用全 1 的 `gt_handle_visibility` 做正式 mug 旋转评估。

## 3. 生成统一测试输入

运行：

```bash
python prepare_real275_test.py
```

脚本按同名文件合并：

```text
test_trainedwoMask/results_test_scene_x_xxxx.pkl
test_trainedwithMask/results_test_scene_x_xxxx.pkl
                         ↓
detection/REAL275/results_real_test_scene_x_xxxx.pkl
```

输出 pkl 应至少包含：

```text
image_path
gt_class_ids
gt_bboxes
gt_RTs
gt_scales
gt_handle_visibility
pred_class_ids
pred_bboxes
pred_scores
pred_masks
```

检查数量：

```bash
find /home/ubuntu/interm/hzq/data/NOCS/detection/REAL275 \
  -name 'results_*.pkl' | wc -l
```

完整 REAL275 应为 `2754`。随后运行：

```bash
python data_preprocess.py
```

确认类别索引生成：

```bash
ls -lh /home/ubuntu/interm/hzq/data/NOCS/detection/real_test_category_dict.json
```

`data_preprocess.py` 默认不打印大量信息；没有异常退出且 JSON 存在即表示完成。

## 4. 配置检查

`config/base.yaml`：

```yaml
test:
  sample_num: 2048
  data_dir: /home/ubuntu/interm/hzq/data/NOCS

ts_checkpoint_dir: /home/ubuntu/interm/hzq/SecondPose/log/REAL275/PN2_1
r_checkpoint_dir: /home/ubuntu/interm/zzm/SecondPose/log/REAL275/VI_Net_geodino
save_path: log/REAL275/results
```

## 5. 运行推理

TS、R 同时使用 epoch 60：

```bash
python test_geodino.py --eval_epoch 60
```

TS、R 同时使用 epoch 44：

```bash
python test_geodino.py --eval_epoch 44
```

当前 `--eval_epoch` 同时控制两个网络：

```text
--eval_epoch 60 → PN2_1/epoch_60.pth + VI_Net_geodino/epoch_60.pth
--eval_epoch 44 → PN2_1/epoch_44.pth + VI_Net_geodino/epoch_44.pth
```

因此这两个命令比较的是完整流水线，不是单独比较 R。若要判断 R 的 epoch 44 与 60，必须固定 TS，例如：

```text
PN2_1 epoch 60 + R epoch 60
PN2_1 epoch 60 + R epoch 44
```

这需要将测试参数拆成独立的 `ts_epoch` 与 `r_epoch`。

## 6. 结果位置

```text
log/REAL275/results/
├── PN2_1_epoch_60/
│   └── VI_Net_geodino_epoch_60/results_real_test_*.pkl
└── PN2_1_epoch_44/
    └── VI_Net_geodino_epoch_44/results_real_test_*.pkl
```

结果 pkl 是二进制文件，通常包含：

```text
gt_class_ids、gt_bboxes、gt_RTs、gt_scales、gt_handle_visibility
pred_class_ids、pred_bboxes、pred_scores、pred_RTs
```

旧的全 1 GT 结果应加 `_old_all1` 后缀，避免与正式结果混淆。

## 7. 指标解释

重点查看 `Compute independent mAP`：

```text
5 degree, 2cm
5 degree, 5cm
10 degree, 2cm
10 degree, 5cm
```

`5 degree, 2cm` 表示预测同时满足旋转误差小于 5 度、平移误差小于 2 厘米。数值越高越好。

类别编号：

| ID | 类别 |
|---:|---|
| 1 | bottle |
| 2 | bowl |
| 3 | camera |
| 4 | can |
| 5 | laptop |
| 6 | mug |

当 `gt_scales` 来自 `test_trainedwithMask` 后，以下尺寸指标才可正式使用：

```text
3D IoU at 25
3D IoU at 50
3D IoU at 75
CATRE IoU mAP
```

### Mug 杯把可见性

`gt_handle_visibility` 不参与模型前向，只影响评估：

```text
1：杯把可见，mug 按非对称物体评估
0：杯把不可见，mug 按绕 Y 轴对称物体评估
```

必须使用 `test_trainedwithMask` 中逐实例的官方值，不能统一设置为 0 或 1。

## 8. 详细报告与可视化

epoch 60：

```bash
python pose_report.py \
  --result_dir /home/ubuntu/interm/zzm/SecondPose/log/REAL275/results/PN2_1_epoch_60/VI_Net_geodino_epoch_60 \
  --tag epoch_60
```

epoch 44：

```bash
python pose_report.py \
  --result_dir /home/ubuntu/interm/zzm/SecondPose/log/REAL275/results/PN2_1_epoch_44/VI_Net_geodino_epoch_44 \
  --tag epoch_44
```

输出结构：

```text
pose_report_epoch_xx/
├── instance_metrics.csv
├── summary.txt
└── visuals/
    ├── good/
    ├── borderline/
    ├── pose_issue/
    └── detection_issue/
```

| 状态 | 含义 |
|---|---|
| `good` | 检测基本正确，旋转和平移均较准确 |
| `borderline` | 接近阈值，需要结合图片判断 |
| `pose_issue` | 检测框正常，但旋转或平移误差较大 |
| `detection_issue` | 检测框或 mask 与 GT 对应较差 |

可视化中 `GT` 是真实位姿坐标轴，`Pred` 是预测位姿坐标轴。比较 epoch 44 与 60 时应查看同名测试图，并保持数据、检测结果、点数和评估代码完全一致。

## 9. 常见问题

### `no. of test images: 0`

`detection/REAL275` 下没有符合 `results_*.pkl` 的统一测试输入。

### 找不到 `../../data/NOCS/camera/train_list.txt`

`TestDataset` 内部参考数据仍使用旧相对路径。测试与内部参考数据都应使用配置中的绝对 `data_dir`。

### GT 字段缺失

只使用了 `gts/real_test` 或 `test_trainedwoMask`。完整 GT 应从同名的 `test_trainedwithMask` 文件读取。

### `meta` 与 `gt_RTs` 数量不一致

这是手工拼接简化 GT 时出现的问题。改用 `test_trainedwithMask` 的完整 GT 后，不再依赖这种拼接。

### `ConfigDict` 没有 `ts_epoch`

参数已统一为 `eval_epoch`，但代码仍引用旧字段。当前统一模式下应使用 `cfg.eval_epoch`。

### `pynvml`、`xFormers is not available`

这些是环境警告；模型能继续运行时可暂时忽略。

## 10. 正式对比检查表

- `detection/REAL275` 中有 2754 个 pkl。
- GT 来自 `test_trainedwithMask`，预测检测来自 `test_trainedwoMask`。
- `gt_scales` 与 `gt_handle_visibility` 不是临时全 1。
- 两次推理使用相同数据、检测结果、点数和评估代码。
- 比较 R checkpoint 时固定 TS checkpoint。
- 结果目录明确标注 TS epoch 与 R epoch。
- 同时汇报总体指标和六个类别指标。
- 可视化典型成功、检测失败、旋转失败和平移失败样本。

