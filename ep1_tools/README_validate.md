# ep1 权重验证（检测 mAP/NDS + 占用 mIoU）

脚本：`ep1_tools/validate_ckpt.py`
配置：`configs/ep1/r1.py`
权重：`ckpt/r1.pth`

## 用法

只需要给出 **配置路径、模型路径、输出目录**，其余参数都有默认值：

```bash
cd /home/fjm/tong/BEVDet
conda activate bevdet
python ep1_tools/validate_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/
```

- 三个位置参数均可用默认值：`configs/ep1/r1.py`、`ckpt/r1.pth`、`val/<checkpoint 名>/`（r1 → `val/r1/`）
- 一次运行同时完成检测与占用评估，不需要分两次执行，也不再需要 `--eval` 之类的开关
- 仅调试时可选：`--max-frames N`（只跑前 N 帧，此时跳过官方 bbox 评估）、
  `--gpu-id 0`、`--workers 4`

## 评估内容

1. **检测**：官方 nuScenes detection protocol（`NuScenesDataset.evaluate`，
   `detection_cvpr_2019`）：mAP / NDS、mATE/mASE/mAOE/mAVE/mAAE、各类 AP。
2. **占用**：18 类 mIoU（`Metric_mIoU`，`use_image_mask=True`）：
   - GT 取 `labels.npz` 的 `semantics`，中心裁剪到 128×128×16（与训练 `LoadOccGTFromFile(crop_size=128)` 一致）；
   - 只统计 `mask_camera=True` 体素；
   - 类别 0..16 的平均 IoU（排除 free 类 17）。

## 输出（全部在 `val/r1/` 目录下，按模型名分目录）

```text
val/r1/
├── validate_r1.json           # 顶层直接给出 mAP / NDS / occ_mIoU，detail 含完整指标
├── validate_r1.log            # 完整日志，文件开头就是 RESULT 块（mAP/NDS/occ mIoU）
└── bbox/
    └── pts_bbox/
        ├── metrics_summary.json   # nuScenes 官方原始检测汇总（mean_ap / nd_score / label_aps）
        ├── metrics_details.json
        ├── results_nusc.json
        └── plots/
```

- `validate_r1.json` 顶层顺序：

```json
{
  "mAP": 0.2853,
  "NDS": 0.3839,
  "occ_mIoU": 28.22,
  "detail": {
    "config": "...",
    "checkpoint": "...",
    "num_frames": 6019,
    "infer_ms_per_frame": 41.26,
    "occ": { "miou": 28.22, "per_class_iou": { ... } },
    "bbox": { "pts_bbox_NuScenes/mAP": 0.2853, ... }
  }
}
```

> 说明：`val/r1/bbox/pts_bbox/metrics_summary.json` 是 nuScenes 官方 `NuScenesEval` 的原始文件，
> 只包含检测指标（键名是 `mean_ap` / `nd_score`，没有占用 IoU）。检测+占用的合并结果看
> `val/r1/validate_r1.json` 顶层，或直接看终端 / `val/r1/validate_r1.log` 开头的 RESULT 块。

## 示例结果

`ckpt/r1.pth`（新几何配置：检测 ±51.2m@0.8m / 59 depth bins，occ 中心裁剪±25.6m+上采样；训练未完成）在 3090 上全量 val（6019 帧）：

```text
================ RESULT ================
mAP        : 0.2853
NDS        : 0.3839
occ mIoU   : 28.22
frames     : 6019, 41.26 ms/frame (GPU forward)
bbox files : /home/fjm/tong/BEVDet/val/r1/bbox
========================================
mATE 0.7095  mASE 0.2765  mAOE 0.6011  mAVE 0.7902  mAAE 0.2104
```

## 环境说明

- 运行环境：`conda activate bevdet`（`/home/fjm/miniconda3/envs/bevdet`，torch 1.13.0+cu116、
  mmcv 1.7.0、mmdet3d editable 指向 `/home/fjm/tong/BEVDet`）。
- 数据：`data/nuscenes` 软链到 `/home/fjm/tong/datasets/nuscenes`，包含
  `bevdetv3-nuscenes_infos_val.pkl`、`samples/`、`gts/`。
- 若重新 clone 仓库后 import `mmdet3d.models` 报缺少 `bev_pool_v2_ext`，需要把训练机上编译好的
  `mmdet3d/ops/bev_pool_v2/bev_pool_v2_ext.cpython-38-x86_64-linux-gnu.so` 拷过来（或用
  `python setup.py build_ext --inplace` 重新编译）；当前 3090 仓库已放好，可直接运行。
