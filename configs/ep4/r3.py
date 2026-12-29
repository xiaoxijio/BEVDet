# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r3：ep4/r1 关闭 LiDAR 深度监督（depth_loss_weight=0）的对照实验。

对应 ep3/r3，用于在 EfficientNetB0 + 强增广 + 时序融合配置下判断
depth_loss_weight=0.05 是否真正带来收益。除 backbone/neck 外与 ep3/r3 一致。

训练命令：
    bash tools/dist_train.sh configs/ep4/r3.py 4 --work-dir work_dirs/ep4_r3
"""
_base_ = ['../ep3/r3.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'work_dirs/ep1_r1/epoch_20_ema.pth'
