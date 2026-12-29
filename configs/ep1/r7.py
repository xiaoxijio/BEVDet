# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r7：在 r1 基础上增加 LiDAR 深度监督（只改训练，不改推理/导出结构）。

在 r1 基础上只改训练相关部分：
  * 模型增加 ``depth_loss_weight=0.05``，在 forward_train 中对
    LSSViewTransformerOnnx 的 raw depth logits 与 LiDAR 投影深度图做
    softmax 交叉熵监督（复用 BEVDepth 的 get_downsampled_gt_depth /
    get_depth_loss 逻辑，按 grid_config 的 59 个深度 bin 生成 one-hot 目标）；
  * train_pipeline 在 BEVAug 之后增加 LoadPointsFromFile + PointToMultiViewDepth
    （downsample=1，按 grid_config 深度范围投影），Collect3D 增加 'gt_depth'；
  * 网络结构、CBGS、损失（det + occ）与 r1 完全一致；默认从 r1 训练完成后
    的权重 warm-start 微调（ckpts/ep1_r1_to_r7.pth，由 build_ep1_variant_ckpt.py
    从 r1 最终 ckpt 生成，结构不变等价于直接 load_from r1 的 epoch_20.pth）。
    也可改回 ckpts/ep1_onnx_init.pth 从 ONNX 权重从头训练。
  * 训练计划：10 epoch 微调，lr=2e-4，step=[8]（第 9~10 epoch 降为 0.1x）。
    注意：2026-12-24 旧的 5 epoch 训练使用的是旧版 depth_loss_weight=1.0
    和 softmax 概率 BCE，loss 被 depth 主导；当前配置已修正为 0.05 + logits
    交叉熵，建议从 r1 权重重新训练，不要直接 resume 旧 epoch_5。

注意：深度监督 loss 只在训练时计算，不参与导出/编译；导出时模型图与 r1 相同。
"""
_base_ = ['./r1.py']

# 以下变量用于覆盖 train_pipeline（mmcv 1.7 子配置无法直接引用父配置变量，
# 数值与 r1.py 完全保持一致）
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
data_config = {
    'cams': [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    'Ncams': 6,
    'input_size': (256, 704),
    'src_size': (900, 1600),
    'resize': (-0.06, 0.11),
    'rot': (-5.4, 5.4),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}
grid_config = {
    'x': [-51.2, 51.2, 0.8],
    'y': [-51.2, 51.2, 0.8],
    'z': [-5.0, 3.0, 8.0],
    'depth': [1.0, 60.0, 1.0],
}
bda_aug_conf = dict(
    rot_lim=(-0.0, 0.0),
    scale_lim=(1.0, 1.0),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)
file_client_args = dict(backend='disk')

model = dict(depth_loss_weight=0.05)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
    # 中心裁剪 200x200 -> 128x128，与 0.4m 近场网格对应
    dict(type='LoadOccGTFromFile', crop_size=128),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names),
    # 深度监督：读取 LiDAR 点并投影到各相机像素得到 gt_depth
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='PointToMultiViewDepth',
        downsample=1,
        grid_config=grid_config),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=[
            'img_inputs', 'gt_bboxes_3d', 'gt_labels_3d',
            'voxel_semantics', 'mask_lidar', 'mask_camera', 'gt_depth'
        ])
]

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))


# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r7.py \
#       --base-ckpt work_dirs/ep1/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r7.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_onnx_init.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r7.pth'

# 从 r1 最终权重微调：10 个 epoch，lr=2e-4，step=[8]，第 9~10 epoch 降为 0.1x。
runner = dict(type='EpochBasedRunner', max_epochs=10)
lr_config = dict(step=[8])
