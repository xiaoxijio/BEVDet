# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r6：从 ep3/r1 EMA 权重微调 —— 多 sweep 稠密深度 GT + depth 残差块。

相对 ep3/r1 的改动：
  1. 训练 pipeline 在 LoadPointsFromFile 之后增加
     `LoadPointsFromMultiSweeps(sweeps_num=4, test_mode=True, remove_close=True)`，
     把当前关键帧 + 最近 4 个 LiDAR sweep 都变换到关键帧 LiDAR 坐标系，
     再投影到 6 路相机生成更稠密的 `gt_depth`；
  2. `LSSViewTransformerOnnx` 打开 `depth_pre_residual=True`：在 1x1 depth_net
     前加一个零初始化的 3x3 Conv 残差块（标准 Conv/ReLU/Add，无特殊算子）；
  3. depth_loss_weight 0.05 -> 0.10（使用稳定的 softmax CE depth loss）；
  4. 从 ep3/r1 epoch_20_ema.pth 初始化（其余模块完全一致，新 depth_pre 为零）；
     10 epoch 微调，lr=1e-4，step=[8]。

注意：多 sweep 深度 GT 会增加数据读取/投影耗时；如太慢可把 sweeps_num 改为 0~2。

训练命令：
    bash tools/dist_train.sh configs/ep3/r6_depth_sweep.py 4 \
        --work-dir work_dirs/ep3_r6_depth_sweep

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep3/r6_depth_sweep.py \
        work_dirs/ep3_r6_depth_sweep/epoch_10_ema.pth val/ep3_r6/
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
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    # 多 sweep LiDAR 点：变换到关键帧 LiDAR 系后一起投影成稠密深度 GT
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=4,
        load_dim=5,
        use_dim=[0, 1, 2, 4],
        file_client_args=file_client_args,
        pad_empty_sweeps=False,
        remove_close=True,
        test_mode=True),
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

model = dict(
    img_view_transformer=dict(depth_pre_residual=True),
    depth_loss_weight=0.10)

data = dict(
    train=dict(
        dataset=dict(
            pipeline=train_pipeline,
            with_prev=True,
            with_prev2=True)))

load_from = 'ckpts/ep3_r6_init.pth'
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
