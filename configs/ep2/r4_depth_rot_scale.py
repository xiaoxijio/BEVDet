# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r4_depth_rot_scale：共享 BEV 时序融合 + LiDAR 深度监督 + BEV 旋转缩放增广。

组合 ep2/r2_depth 与 ep2/r3_rot_scale 的两项改动：
  * 模型设置 ``depth_loss_weight=0.05``：对当前帧 view transformer 的 59 bins
    depth softmax 增加 LiDAR 投影深度 BCE 监督（上一帧不计算深度 loss）；
  * bda_aug_conf 开启 rot_lim=(-22.5, 22.5)、scale_lim=(0.95, 1.05)、
    flip_dx/flip_dy=0.5；
  * train_pipeline：
      PrepareTemporalImageInputs -> LoadAnnotations ->
      LoadOccGTFromFile(crop_size=None)（完整 200x200x16 GT） ->
      BEVAug(occ_rot_scale=True, occ_crop_size=128, occ_voxel_size=0.4) ->
      LoadPointsFromFile -> PointToMultiViewDepth ->
      ObjectRangeFilter -> ObjectNameFilter ->
      DefaultFormatBundle3D -> Collect3D（含 prev_img_inputs、gt_depth 等）
  * 当前帧/上一帧共用同一图像增广参数与同一 bda；时序 warp 支持旋转/缩放；
    其余模型结构、CBGS、优化器与 ep2/r1 完全一致，初始化仍从 ep1/r1 最终
    EMA 权重 warm-start（继承 r1.py）。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep2/r4_depth_rot_scale.py 4 \
        --work-dir work_dirs/ep2_r4_depth_rot_scale

验证命令（检测 mAP/NDS + occ mIoU）：
    python ep1_tools/validate_ckpt.py configs/ep2/r4_depth_rot_scale.py \
        work_dirs/ep2_r4_depth_rot_scale/epoch_5_ema.pth \
        val/ep2_r4_depth_rot_scale/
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
    rot_lim=(-22.5, 22.5),
    scale_lim=(0.95, 1.05),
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
    # 完整 200x200x16 occ GT；BEVAug 做旋转/缩放/翻转重采样后中心裁剪 128
    dict(type='LoadOccGTFromFile', crop_size=None),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        occ_rot_scale=True,
        occ_crop_size=128,
        occ_voxel_size=0.4),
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
