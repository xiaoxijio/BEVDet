# ep1（BEVDet 检测 + FlashOCC 占用）权重验证

脚本：`ep1_tools/validate_ckpt.py`  
配置：`configs/ep1/r1.py`  
权重：`ckpts/r1.pth`（`work_dirs/ep1_r1/epoch_1_ema.pth`）

## 功能

在 nuScenes `val` 上验证 r1 联合模型（单个 checkpoint）的两项精度：

1. **检测**：按官方 nuScenes detection protocol（`NuScenesDataset.evaluate`，`detection_cvpr_2019`）计算 mAP / NDS 以及 mATE/mASE/mAOE/mAVE/mAAE、各类 AP。
2. **占用**：按 FlashOCC/Occ3D 协议计算 18 类 mIoU：
   - GT 取 `labels.npz` 的 `semantics`，中心裁剪到 128×128×16（与训练 `LoadOccGTFromFile(crop_size=128)` 一致，范围 ±25.6 m，体素 0.4 m）；
   - 只统计 `mask_camera=True`（相机可见）体素；
   - mIoU 对类别 0..16 取平均（排除 free 类 17），与 `mmdet3d/datasets/occ_metrics.py` 的 `Metric_mIoU` 一致。

脚本直接用 `build_dataset(cfg.data.test)`（`r1.py` 中 test/val 使用同一 val pkl：`data/nuscenes/bevdetv3-nuscenes_infos_val.pkl`，6019 帧），并通过 `build_dataloader` + `MMDataParallel` 逐帧前向，流程与 `tools/test.py` 一致。

## 环境

```bash
cd /root/BEVDet
/root/miniconda3/envs/bevdet/bin/python -c "import torch, mmcv, mmdet3d"
# 数据链接：data/nuscenes -> /root/autodl-tmp/nuscenes（val pkl + samples + gts 均需存在）
```

## 用法

```bash
cd /root/BEVDet

# 全量 val：同时评估 bbox (mAP/NDS) + occ (mIoU)
/root/miniconda3/envs/bevdet/bin/python ep1_tools/validate_ckpt.py \
    --config configs/ep1/r1.py \
    --checkpoint ckpts/r1.pth \
    --eval bbox occ \
    --workers 12 --gpu-id 1 \
    --out ep1_tools/results/validate_r1.json \
    --bbox-out work_dirs/ep1_r1/val_bbox

# 快速冒烟（只跑前 N 帧，仅 occ；帧数不足时跳过官方 bbox eval）
/root/miniconda3/envs/bevdet/bin/python ep1_tools/validate_ckpt.py \
    --max-frames 16 --workers 4 --gpu-id 0

# 只做 occ 评估（全量）
/root/miniconda3/envs/bevdet/bin/python ep1_tools/validate_ckpt.py --eval occ
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `configs/ep1/r1.py` | 模型配置 |
| `--checkpoint` | `ckpts/r1.pth` | 待验证权重（`strict=True` 加载） |
| `--eval` | `bbox occ` | 评估项：`bbox` / `occ` |
| `--max-frames` | `0` | 只跑前 N 帧（0=全量 6019 帧）；部分帧时跳过官方 bbox eval |
| `--gpu-id` | `0` | 使用的 GPU |
| `--workers` | `4` | DataLoader worker 数（128 核机器建议 12） |
| `--out` | 空 | 输出 summary JSON 路径 |
| `--bbox-out` | `work_dirs/ep1_r1/val_bbox` | nuScenes `results_nusc.json` / `metrics_summary.json` 目录 |
| `--save-results` | 空 | 可选：把逐帧原始结果保存为 pickle（全量约 1.6 GB，含 occ uint8 体素） |
| `--occ-crop` | `128` | 占用 GT 中心裁剪尺寸 |

## 示例结果（ckpts/r1.pth，全量 6019 帧，RTX vGPU-32GB）

```text
Inference done in 449.5s (0.075s/frame, 12 workers)

===== Occupancy mIoU (mask_camera=True, 128^3 crop) =====
===> mIoU of 6019 samples: 30.18

===== Detection mAP / NDS (nuScenes protocol) =====
mAP = 0.1881, NDS = 0.2547
mATE = 0.7402, mASE = 0.2952, mAOE = 1.0390, mAVE = 1.0445, mAAE = 0.3582
```

各类检测 AP（0.5/4.0 m）摘要：car 0.113/0.457，truck 0.000/0.191，
construction_vehicle 0.000/0.052，bus 0.003/0.241，trailer 0.000/0.093，
barrier 0.143/0.538，motorcycle 0.021/0.197，bicycle 0.027/0.208，
pedestrian 0.076/0.361，traffic_cone 0.175/0.618。

完整结果见 `ep1_tools/results/validate_r1.json`：
- `occ.miou` / `occ.per_class_iou`
- `bbox["pts_bbox_NuScenes/mAP"]`、`bbox["pts_bbox_NuScenes/NDS"]` 等
- nuScenes 原始评估文件在 `work_dirs/ep1_r1/val_bbox/pts_bbox/`

> 说明：`ckpts/r1.pth` 是 `MEGVIIEMAHook` 的 `epoch_1_ema` 权重，只训练了 1 个 epoch，
> 以上数值是当前早期 checkpoint 的基线；后续继续训练后用同一脚本复测即可。

## 注意事项

- 占用评估只使用 `mask_camera`，且 GT 从 200×200 中心裁剪到 128×128；若换用未裁剪的
  gts 路径或关闭 `use_image_mask`，数值会不同。
- 官方 nuScenes 检测评估要求 6019 帧结果齐全，`--max-frames` 小于 6019 时脚本会打印告警并跳过 bbox eval。
- 脚本内部调用了 `NuScenesDataset.evaluate`（父类实现）来做检测评估，因为
  `NuScenesDatasetOccpancy.evaluate` 被重写为只做占用评估。
