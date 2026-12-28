# Copyright (c) Phigent Robotics. All rights reserved.
"""ep4/r5：ep3/r5_iou_rare 的骨干替换版本（EfficientNetB0HZ）。

相对 ep3/r5_iou_rare 仅替换 backbone/neck；保持旋转 GIoU loss、稀有类
class_weight/reg_class_weight、放宽后处理（score 0.05 / topK 1000）、
BEV 强增广和共享 BEV 时序融合不变。初始化 checkpoint 由 ep4 的基线权重
生成（见 configs/ep4/README.md；推荐从 ep4/r1 EMA，或按需从 ep4/r0）。

训练命令：
    bash tools/dist_train.sh configs/ep4/r5_iou_rare.py 4 \
        --work-dir work_dirs/ep4_r5_iou_rare
"""
_base_ = ['../ep3/r5_iou_rare.py']

model = dict(
    img_backbone=dict(_delete_=True, type='EfficientNetB0HZ', pretrained=None),
    img_neck=dict(in_channels=[112, 1280]),
)

load_from = 'ckpts/ep4_r5_init.pth'
