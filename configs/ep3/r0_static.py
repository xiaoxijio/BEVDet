# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r0_static：单帧强基线（我建议先跑的主配置）——不启用时序融合。

为什么先跑单帧：
  1. 官方 BEVDet4D 的 val 结果表明 4D 融合主要提升 NDS/速度，mAP 基本不涨
     （BEVDet-R50-CBGS 30.85/39.41 -> 4D 31.57/44.85，mAP 仅 +0.7）；
  2. 当前目标是 mAP 37 / occ mIoU 35，主要瓶颈在 backbone 特征、检测头、
     稀有类和增广；先单帧把新 MobileNetV4 backbone/FPN/强增广/类别加权/
     深度监督 0.05 训到最好，可以少 3 帧训练开销（3x 计算/数据）并直接定位
     新 backbone 与增广的收益；
  3. 后续可用 ep3/r1 或 r2 在此基础上启用时序融合（warm-start 或继续训），
     把时序作为独立消融，不会把 backbone/增广问题与时序问题混在一起。

相对 ep1/r1 改动：
  * MobileNetV4-Conv-Medium（ImageNet 权重）+ FPN [160,960]->256；
  * 标准 CenterHead（从 r1 复制权重 warm-start）+ class_weight 稀有类加权；
  * BEV 旋转 ±22.5°/缩放 0.95~1.05/翻转/随机平移 + occ 体素逆映射重采样；
  * 图像 PMD 光度扰动 + GridMask（use_grid_mask=True，仅训练生效）；
  * depth_loss_weight=0.05；CBGS 保留；20 epoch、lr=2e-4、step=[16]。

训练命令：
    bash tools/dist_train.sh configs/ep3/r0_static.py 4 --work-dir work_dirs/ep3_r0_static
"""
_base_ = ['../ep1/r1.py']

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
    flip_dy_ratio=0.5,
    tran_lim=[0.3, 0.3, 0.0])
file_client_args = dict(backend='disk')

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
    dict(type='LoadOccGTFromFile', crop_size=None),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        occ_rot_scale=True,
        occ_crop_size=128,
        occ_voxel_size=0.4),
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

test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config),
    dict(type='LoadAnnotations'),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=False),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['points', 'img_inputs'])
        ])
]

model = dict(
    use_grid_mask=True,
    img_backbone=dict(
        type='MobileNetV4Medium',
        pretrained='ckpts/mobilenetv4_conv_medium.e500_r256_in1k.pth',
        out_stages=(2, 4)),
    img_neck=dict(
        type='CustomFPN',
        in_channels=[160, 960],
        out_channels=256,
        num_outs=1,
        start_level=0,
        out_ids=[0],
        upsample_cfg=dict(mode='bilinear', align_corners=False)),
    pts_bbox_head=dict(
        class_weight=[0.8, 1.0, 2.0, 0.8, 1.8, 0.8, 1.2, 1.5, 1.0, 0.8]),
    depth_loss_weight=0.05)

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)),
    val=dict(
        pipeline=test_pipeline),
    test=dict(
        pipeline=test_pipeline))

load_from = 'ckpts/ep3_static_init.pth'
optimizer = dict(lr=2e-4)
runner = dict(type='EpochBasedRunner', max_epochs=20)
lr_config = dict(step=[16])
custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
        max_keep_ckpts=2),
]
