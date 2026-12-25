# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r3_rot_scale：在 ep2/r1 共享 BEV 时序融合基础上开启 BEV 旋转/缩放增广。

在 ep2/r1.py 基础上只改训练数据增广（复用 ep1/r8 新增的 occupancy 体素 GT
旋转/缩放重采样实现）：
  * bda_aug_conf 恢复官方 BEVDet 配置：rot_lim=(-22.5, 22.5)、
    scale_lim=(0.95, 1.05)、flip_dx/flip_dy=0.5；
  * train_pipeline 用 ``LoadOccGTFromFile(crop_size=None)`` 加载完整
    200x200x16 occ GT，BEVAug 设置 ``occ_rot_scale=True, occ_crop_size=128,
    occ_voxel_size=0.4``，按与检测框/点云相同的 bda 逆映射重采样后中心裁剪；
  * 当前帧与上一帧使用同一套图像增广参数及同一份 bda；时序 warp 公式
    M = G @ T @ G^-1 已显式支持 bda 旋转/缩放/翻转，prev_img_inputs、
    with_prev、CBGS、检测+占用模型结构与 ep2/r1 完全一致；
  * 不增加深度监督（与 ep2/r1 相同）。初始化仍从 ep1/r1 最终 EMA 权重
    warm-start（继承 r1.py）。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep2/r3_rot_scale.py 4 \
        --work-dir work_dirs/ep2_r3_rot_scale

验证命令（检测 mAP/NDS + occ mIoU）：
    python ep1_tools/validate_ckpt.py configs/ep2/r3_rot_scale.py \
        work_dirs/ep2_r3_rot_scale/epoch_5_ema.pth val/ep2_r3_rot_scale/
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
bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5),
    scale_lim=(0.95, 1.05),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)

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
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=[
            'img_inputs', 'prev_img_inputs', 'gt_bboxes_3d', 'gt_labels_3d',
            'voxel_semantics', 'mask_lidar', 'mask_camera'
        ])
]

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))
