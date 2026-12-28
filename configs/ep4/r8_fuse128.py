# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r8：ep3/r8_fuse128 的骨干替换版本（EfficientNetB0HZ）。

相对 ep3/r8_fuse128 仅替换 backbone/neck；保持 2 帧 + 128x128 直接融合
（state_stride=1、use_hidden_dw=True）和强增广不变。初始化 checkpoint 由
ep4 基线权重生成（见 configs/ep4/README.md）。

训练命令：
    bash tools/dist_train.sh configs/ep4/r8_fuse128.py 4 \
        --work-dir work_dirs/ep4_r8_fuse128
"""
_base_ = ['../ep3/r8_fuse128.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'ckpts/ep4_r8_init.pth'
