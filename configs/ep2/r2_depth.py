# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r2_depth：在 ep2/r1 共享 BEV 时序融合基础上增加 LiDAR 深度监督。

在 ep2/r1.py 基础上只改训练部分：
  * 模型设置 ``depth_loss_weight=0.05``：forward_train 中对当前帧
    LSSViewTransformerOnnx 的 depth softmax 输出（59 bins）与 LiDAR 投影深度
    图做 masked BCE（复用 ep1/r7 的 depth loss 逻辑）；上一帧只用于时序 BEV
    对齐，不计算深度监督；
  * train_pipeline 在 BEVAug 后增加 LoadPointsFromFile +
    PointToMultiViewDepth(downsample=1, grid_config=grid_config)，Collect3D
    增加 'gt_depth'；其余时序 pipeline（PrepareTemporalImageInputs、
    prev_img_inputs、occ GT、CBGS、数据增广均为仅翻转）与 ep2/r1 一致；
  * 网络结构/时序融合模块/占用分支与 ep2/r1 完全一致，损失增加深度 BCELoss；
    depth 监督只作用于当前帧 view transformer 的 depth 分支，不改变检测/占用
    前向结构；初始化仍从 ep1/r1 最终 EMA 权重 warm-start（继承 r1.py）。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep2/r2_depth.py 4 \
        --work-dir work_dirs/ep2_r2_depth

验证命令（检测 mAP/NDS + occ mIoU）：
    python ep1_tools/validate_ckpt.py configs/ep2/r2_depth.py \
        work_dirs/ep2_r2_depth/epoch_5_ema.pth val/ep2_r2_depth/
"""
_base_ = ['./r1.py']

# 以下变量用于覆盖 train_pipeline（mmcv 1.7 子配置无法直接引用父配置变量）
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
        type='PrepareTemporalImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
    dict(type='LoadOccGTFromFile', crop_size=128),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names),
    # 深度监督：读取当前帧 LiDAR 点并投影到 6 路相机得到 gt_depth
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
            'img_inputs', 'prev_img_inputs', 'gt_bboxes_3d', 'gt_labels_3d',
            'voxel_semantics', 'mask_lidar', 'mask_camera', 'gt_depth'
        ])
]

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))
