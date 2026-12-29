# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r9：在 r1 基础上只增加稀有类 heatmap class_weight（仅训练 loss，不改结构和推理）。

相对 r1 只改一处：
  * model.pts_bbox_head.class_weight = [0.8, 1.0, 2.0, 0.8, 1.8, 0.8, 1.2, 1.5, 1.0, 0.8]，
    与 ep3/r0_static、ep4/r0_static 保持一致；
  * 其余模型结构、BEV 增广（仅翻转）、CBGS、det + occ loss、depth_loss_weight=0
    均与 r1 完全相同；不改变导出/部署计算图。

初始化与训练：
  * 模型结构与 r1 完全相同，默认从 r1 最终权重 warm-start 微调：
        python tools/build_ep1_variant_ckpt.py configs/ep1/r9_class_weight.py \
            --base-ckpt work_dirs/ep1/ep1_r1/epoch_20.pth \
            --out ckpts/ep1_r1_to_r9.pth
  * 训练计划：10 epoch，lr=2e-4，step=[8]，第 9~10 epoch 学习率降为 0.1x。

训练命令：
    bash tools/dist_train.sh configs/ep1/r9_class_weight.py 4 \
        --work-dir work_dirs/ep1/ep1_r9
"""
_base_ = ['./r1.py']

model = dict(
    pts_bbox_head=dict(
        # car, truck, construction_vehicle, bus, trailer, barrier,
        # motorcycle, bicycle, pedestrian, traffic_cone
        class_weight=[0.8, 1.0, 2.0, 0.8, 1.8, 0.8, 1.2, 1.5, 1.0, 0.8]))

load_from = 'ckpts/ep1_r1_to_r9.pth'

# 从 r1 最终权重微调：10 个 epoch，lr=2e-4，step=[8]，第 9~10 epoch 降为 0.1x
runner = dict(type='EpochBasedRunner', max_epochs=10)
lr_config = dict(step=[8])
