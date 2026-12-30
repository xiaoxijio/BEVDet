# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r5_iou_rare：时序基线上用 3D GIoU loss + 放宽后处理改善稀有类/定位。

相比 ep1/r9 的做法，这里不再对 heatmap 做 class_weight（ep1/r9 已证明
warm-start 下会过拟合、总体 mAP 下降），而是：
  1. CenterHead 增加解码后旋转 3D box 的 GIoU loss（iou_loss_weight=0.5），
     让回归直接优化 3D IoU，有利于稀有类/小目标定位（训练专用，不进导出图）；
  2. 放宽验证/后处理：score_threshold 0.1->0.05，bbox decode max_num 500->1000，
     pre_max_size 2000 / post_max_size 1000 / max_per_img 1000，避免稀有类低分框
     被 topK/NMS 截断（部署端 CPU 后处理需对应放宽）。
  3. 不使用 heatmap class_weight / reg_class_weight；其余结构与 ep2/r1 一致。
"""
_base_ = ['./r1.py']

model = dict(
    pts_bbox_head=dict(
        bbox_coder=dict(max_num=1000, score_threshold=0.05),
        iou_loss_weight=0.5,
        iou_loss_type='giou'),
    test_cfg=dict(
        pts=dict(
            score_threshold=0.05,
            pre_max_size=2000,
            post_max_size=1000,
            max_per_img=1000)))
