# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r7：从 ep3/r1 EMA 权重微调 —— 简化成 2 帧时序（只用上一帧单帧特征）。

当前 ep3/r1 训练用 3 帧截断展开（t, t-1, t-2）模拟“上一帧融合状态”的递归，
需要读取 18 张图并多跑一次 prev2 前向。本配置改成只使用相邻上一帧：
  - train/val/test 数据集 `with_prev2=False`，pipeline 只加载 current + prev
    共 12 张图（省 1/3 数据 CPU/IO/显存）；
  - 模型结构不变，`BEVSharedTemporalFusion` 在缺少 prev2 时自动退化为
    `prev_fused = cur64(prev)`（即上一帧单帧共享 BEV 经下采样后的状态），
    当前帧仍做 ego-motion + bda 的 Gather warp 和门控残差融合；
  - 推理时缓存上一帧单帧 shared BEV 即可，不再是递归状态，训练/部署一致。
  - 从 ep3/r1 epoch_20_ema.pth 初始化（融合模块/backbone/head 全部沿用），
    10 epoch 微调，lr=1e-4，step=[8]。

训练命令：
    bash tools/dist_train.sh configs/ep3/r7_temporal2.py 4 \
        --work-dir work_dirs/ep3_r7_temporal2

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep3/r7_temporal2.py \
        work_dirs/ep3_r7_temporal2/epoch_10_ema.pth val/ep3_r7/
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
        type='PrepareTemporalImageInputs',
        is_train=True,
        data_config=data_config,
        with_prev2=False,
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
            'img_inputs', 'prev_img_inputs', 'prev2_img_inputs',
            'gt_bboxes_3d', 'gt_labels_3d', 'voxel_semantics',
            'mask_lidar', 'mask_camera', 'gt_depth'
        ],
        optional_keys=['prev_img_inputs', 'prev2_img_inputs'])
]

test_pipeline = [
    dict(
        type='PrepareTemporalImageInputs',
        data_config=data_config,
        with_prev2=False,
        num_threads=6),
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
            dict(
                type='Collect3D',
                keys=['points', 'img_inputs', 'prev_img_inputs',
                      'prev2_img_inputs'],
                optional_keys=['prev_img_inputs', 'prev2_img_inputs'])
        ])
]

data = dict(
    workers_per_gpu=8,
    train=dict(
        dataset=dict(
            pipeline=train_pipeline,
            with_prev=True,
            with_prev2=False)),
    val=dict(
        pipeline=test_pipeline,
        with_prev=True,
        with_prev2=False),
    test=dict(
        pipeline=test_pipeline,
        with_prev=True,
        with_prev2=False))

load_from = 'ckpts/ep3_r7_init.pth'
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
