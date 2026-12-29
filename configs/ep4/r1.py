# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r1：ep3/r1 的骨干替换对照实验（EfficientNetB0HZ + 共享 BEV 时序融合）。

相对 ep3/r1 只把 MobileNetV4Medium backbone + FPN [160,960] 换回
EfficientNetB0HZ + FPN [112,1280]；其余与 ep3/r1 完全一致（强增广、PMD、
GridMask、class_weight、depth_loss_weight=0.05、64x64 共享 BEV 递归时序融合）。
新增的 shared_temporal_fusion 参数在加载 r1 权重后保持零初始化 out_conv，
初始 forward 等价于单帧。

初始化：`work_dirs/ep1_r1/epoch_20_ema.pth`（EfficientNetB0 + ep1/r1 下游模块）；与 ep3/r1 使用
r1 EMA 下游 + MobileNetV4 ImageNet backbone 初始化相对应。

训练命令：
    bash tools/dist_train.sh configs/ep4/r1.py 4 --work-dir work_dirs/ep4_r1
"""
_base_ = ['../ep3/r1.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'work_dirs/ep1_r1/epoch_20_ema.pth'
