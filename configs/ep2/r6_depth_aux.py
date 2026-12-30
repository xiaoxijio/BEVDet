# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r6_depth_aux：改进版深度监督——多 sweep 稠密深度 + detached 梯度。

针对 ep1/r7 深度监督失败的改进：
  * ep1/r7 的 depth loss 直接反传到共享 backbone/FPN 和共享 depth_net，在已收敛
    权重上继续微调会扰动主任务特征并过拟合（训练 loss 降到 0.78，但 mAP 0.2723
    < 0.2805）；
  * 本配置在 view transformer 开启 depth_grad_detach=True：depth loss 用
    detach 后的共享图像特征单独计算 depth logits，只更新 depth_net，不回传到
    backbone/FPN/view transformer 的共享特征（推理图不变）；
  * 深度 GT 使用关键帧 + 最近 4 个 LiDAR sweep 投影到 6 路相机，显著提高有效
    深度像素密度（减少稀疏 keyframe 点的噪声）；depth_loss_weight=0.05，
    使用 raw logits 的 softmax 交叉熵；
  * 其余模型结构/增广/时序融合/初始化与 ep2/r1 一致，无 class_weight。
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
    img_view_transformer=dict(depth_grad_detach=True),
    depth_loss_weight=0.05)

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))
