# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r4_aug：在 ep2/r1 上增加图像 PMD 光度扰动 + GridMask，抑制过拟合。

相对 ep2/r1 只改训练数据增广：
  * data_config 增加 photo_metric_distortion（亮度/对比度/饱和度/色相扰动，
    rate=0.5），PrepareTemporalImageInputs 对当前/prev/prev2 图像采样；
  * 打开 use_grid_mask=True（训练时随机网格遮挡，验证/导出自动关闭）；
  * 模型结构、融合、损失、初始化与 r1 完全一致，无 depth/class_weight。
"""
_base_ = ['./r1.py']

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
    'pmd': dict(
        rate=0.5,
        brightness_delta=32,
        contrast_lower=0.5,
        contrast_upper=1.5,
        saturation_lower=0.5,
        saturation_upper=1.5,
        hue_delta=18),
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
        data_config=data_config,
        with_prev2=True,
        num_threads=6),
    dict(type='LoadAnnotations'),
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
            'img_inputs', 'prev_img_inputs', 'prev2_img_inputs',
            'gt_bboxes_3d', 'gt_labels_3d', 'voxel_semantics',
            'mask_lidar', 'mask_camera'
        ],
        optional_keys=['prev_img_inputs', 'prev2_img_inputs'])
]

model = dict(use_grid_mask=True)

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))
