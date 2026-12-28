# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r7：ep3/r7_temporal2 的骨干替换版本（EfficientNetB0HZ）。

相对 ep3/r7_temporal2 仅替换 backbone/neck；保持 2 帧时序（仅 current+prev，
with_prev2=False）、64x64 共享 BEV 融合和强增广不变。初始化 checkpoint 由
ep4 基线权重生成（见 configs/ep4/README.md）。

训练命令：
    bash tools/dist_train.sh configs/ep4/r7_temporal2.py 4 \
        --work-dir work_dirs/ep4_r7_temporal2
"""
_base_ = ['../ep3/r7_temporal2.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'ckpts/ep4_r7_init.pth'
