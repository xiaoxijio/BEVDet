# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r8：在 r1 基础上恢复 BEV 旋转/缩放增广的联合训练（检测 + 占用）。

背景：
  ep1/r1 为了匹配占用体素 GT（BEVAug 原来只对 voxel_semantics 做了 XY 翻转），
  把 BEV 旋转/缩放增广关掉了（rot_lim=(0,0), scale_lim=(1,1)），导致检测
  mAP 平台期低于官方 BEVDet（官方使用 rot ±22.5°、scale 0.95~1.05）。
  r8 给 BEVAug 补上与检测框/点云完全一致的 occupancy 体素 XY 旋转/缩放/翻转
  重采样，使检测和占用可以一起开启完整的 BEV 增广。

实现要点（mmdet3d/datasets/pipelines/loading.py 中 BEVAug）：
  * r8 的 train_pipeline 使用 ``LoadOccGTFromFile`` 不裁剪（加载完整
    200x200x16，覆盖 ±40m×±40m、0.4m 体素），然后 BEVAug 设置
    ``occ_rot_scale=True, occ_crop_size=128``；
  * BEVAug 对 voxel_semantics/mask_lidar/mask_camera 用与检测相同的 bda
    逆映射做最近邻重采样：增强后坐标系中中心裁剪的 128x128 每个格心 q，
    反算原始坐标 p = R^-1 (q - t)，在完整 200x200 源网格中取最近邻体素；
    先对完整网格变换再中心裁剪，可保留旋转后从 ±25.6m 外进入视野的区域；
    裁剪范围外（极少，落在完整 ±40m 之外）语义填 255（ignore_index），
    掩码置 0；z 方向保持原高度索引不变；
  * 后续检测头与占用头看到的是同一套 bda 增强后的 BEV 特征和 GT，几何严格
    对齐；翻转与原有实现等价（可用单元测试验证与 [::-1] 完全一致）。

初始化与训练：
  * 模型结构、损失（det + occ）、CBGS 与 r1 完全一致；默认从 r1 最终权重
    warm-start 微调 10 epoch，lr=2e-4，step=[8]（第 9~10 epoch 降为 0.1x）。
    已有 5 epoch 结果可用 --resume-from epoch_5.pth 继续训练剩余 5 epoch。
  * 由 build_ep1_variant_ckpt.py 从 r1 最终权重生成同名权重（结构不变）：
        python tools/build_ep1_variant_ckpt.py configs/ep1/r8.py \
            --base-ckpt work_dirs/ep1_r1/epoch_20.pth \
            --out ckpts/ep1_r1_to_r8.pth
  * 也可将 load_from 改为 ckpts/ep1_onnx_init.pth / work_dirs/ep1_r1/epoch_20.pth
    并按需要调整 runner.max_epochs 与 lr_config 做更长训练。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep1/r8.py 4 --work-dir work_dirs/ep1_r8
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

# r8：恢复官方 BEVDet 级别的 BEV 旋转/缩放增广（同时 occ GT 也按相同 bda
# 重采样），保留 r1 的翻转比例
bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5),
    scale_lim=(0.95, 1.05),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
    # r8 需要完整 200x200x16 occ GT：BEVAug 旋转/缩放后中心裁剪 128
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
            'img_inputs', 'gt_bboxes_3d', 'gt_labels_3d',
            'voxel_semantics', 'mask_lidar', 'mask_camera'
        ])
]

data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline)))

# 从 r1 最终训练权重 warm-start 微调（结构不变）
load_from = 'ckpts/ep1_r1_to_r8.pth'

# 默认 10 个 epoch，lr=2e-4，step=[8]，第 9~10 epoch 降为 0.1x
runner = dict(type='EpochBasedRunner', max_epochs=10)
lr_config = dict(step=[8])
