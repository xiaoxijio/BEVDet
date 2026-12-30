# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r5：从 ep3/r1 EMA 权重微调 —— 旋转 3D IoU/GIoU loss + 稀有类加权。

相对 ep3/r1 的改动（全部是训练/后处理侧，不改变导出的网络结构）：
  1. CenterHead 增加解码后 3D box 的 Rotated GIoU loss（`iou_loss_weight=0.5`），
     直接约束 xy/z/whl/yaw 的联合定位（r1 的 AP@dist0.5/1 偏低，稀有类更明显）；
  2. 稀有类回归加权：新增 `reg_class_weight`，对回归 L1 和 IoU loss 的正样本
     按类别加权（不使用 r9 的 heatmap class_weight）；
  3. 后处理放宽稀有类召回：score_threshold 0.1->0.05，max_per_img / topK 500->1000
     （只影响 NMS/后处理，部署前后处理需对应放宽；如果板端 CPU 预算紧可改回）。
  4. 初始化从 **ep3/r1 的 epoch_20_ema.pth** 复制（同结构），不再从 ep1/r1 init
     重新训练；10 epoch 微调，lr=1e-4，step=[8]。

训练命令：
    bash tools/dist_train.sh configs/ep3/r5_iou_rare.py 4 \
        --work-dir work_dirs/ep3_r5_iou_rare

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep3/r5_iou_rare.py \
        work_dirs/ep3_r5_iou_rare/epoch_10_ema.pth val/ep3_r5/
"""
_base_ = ['./r1.py']

model = dict(
    # 这些微调配置都通过 load_from/resume-from 加载完整 ckpt，backbone 权重
    # 已包含在 ckpt 中；pretrained=None 避免依赖外部 ImageNet 预训练文件
    img_backbone=dict(pretrained=None),
    pts_bbox_head=dict(
        # bbox_coder 的 max_num/score_threshold 也要同步放宽，否则 decode 仍会把
        # topK 限制在 500、且提前过滤 score<=0.1 的稀有类候选
        bbox_coder=dict(max_num=1000, score_threshold=0.05),
        # 仅作用于正样本回归 L1 / IoU loss，按类别加权（不改变推理）
        reg_class_weight=[1.0, 1.5, 2.5, 1.0, 2.0, 1.0, 1.5, 2.0, 1.2, 1.0],
        iou_loss_weight=0.5,
        iou_loss_type='giou'),
    # 放宽后处理，避免稀有类在 topK/NMS 阶段被多数类挤掉；test_cfg 只用于
    # 验证/后处理，不影响 ONNX 网络前向。
    test_cfg=dict(
        pts=dict(
            score_threshold=0.05,
            pre_max_size=2000,
            post_max_size=1000,
            max_per_img=1000)))

load_from = 'ckpts/ep3_r5_init.pth'
find_unused_parameters = False
optimizer = dict(lr=1e-4)
runner = dict(type='EpochBasedRunner', max_epochs=10)
lr_config = dict(step=[8])
custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=3862,
        priority='NORMAL',
        max_keep_ckpts=2),
]
