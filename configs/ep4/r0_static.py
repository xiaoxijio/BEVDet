# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r0_static：ep3/r0_static 的骨干替换对照实验（EfficientNetB0HZ）。

相对 ep3/r0_static 只把 MobileNetV4Medium backbone + FPN [160,960]
换回 ep4 使用的 EfficientNetB0HZ + FPN [112,1280]；其余保持 ep3/r0_static：
  * 强增广：BEV rot ±22.5° / scale 0.95~1.05 / flip / translate + occ 体素重采样
  * 图像 PMD 光度扰动 + GridMask
  * 稀有类 heatmap class_weight
  * 无 depth 监督（ep3/r0_static 已移除 depth pipeline 与 depth_loss）
  * 标准 CenterHead，无时序融合，CBGS，20 epoch / lr=2e-4 / step=[16]

初始化：直接加载 ep1/r1 的权重（`work_dirs/ep1_r1/epoch_20_ema.pth`，EfficientNetB0 + r1 下游模块），
用于与 ep3/r0_static（MobileNetV4 + ImageNet backbone + r1 下游初始化）做骨干对照。

训练命令：
    bash tools/dist_train.sh configs/ep4/r0_static.py 4 \
        --work-dir work_dirs/ep4_r0_static

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep4/r0_static.py \
        ckpt/ep4_r0_static.pth val/ep4_r0/
"""
_base_ = ['../ep3/r0_static.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'work_dirs/ep1_r1/epoch_20_ema.pth'
