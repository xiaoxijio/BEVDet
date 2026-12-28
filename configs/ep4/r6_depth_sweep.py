# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r6：ep3/r6_depth_sweep 的骨干替换版本（EfficientNetB0HZ）。

相对 ep3/r6_depth_sweep 仅替换 backbone/neck；保持多 sweep 深度 GT、
depth_pre_residual、depth_loss_weight=0.10、强增广和时序融合不变。
初始化 checkpoint 由 ep4 基线权重生成（见 configs/ep4/README.md）。

训练命令：
    bash tools/dist_train.sh configs/ep4/r6_depth_sweep.py 4 \
        --work-dir work_dirs/ep4_r6_depth_sweep
"""
_base_ = ['../ep3/r6_depth_sweep.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'ckpts/ep4_r6_init.pth'
