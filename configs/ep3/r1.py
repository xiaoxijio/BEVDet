# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r1：MobileNetV4 + 强数据增广 + bev_encoder 后共享 BEV 递归时序融合。

相对 ep1/r1 的主要改动（目标：检测 mAP 37 / occ mIoU 35，板端 <100ms）：
  1. **Backbone**：换成 MobileNetV4-Conv-Medium（timm
     ``mobilenetv4_conv_medium.e500_r256_in1k.pth`` 预训练权重），输出
     stage2（160ch, 1/16）和 stage4（960ch, 1/32）给 CustomFPN（out=256）。
     训练时保留 BN；部署导出前可调用 backbone.fuse_bn() 把 BN 折进卷积。
  2. **时序融合（bev_encoder 之后，递归融合状态）**：
     - 共享 BEV 特征 [128,128,128] 经卷积下采样到 64x64，在 64x64 上做
       ego-motion + bda 的 Gather 双线性 warp、门控残差融合并缓存为下一帧
       的“融合后状态”（64x64x128，约 2MB）；时序残差双线性上采样回 128x128
       加到当前共享 BEV，检测/占用头仍使用 128x128 高分辨率特征；
     - 训练使用 3 帧截断展开（t, t-1, t-2）：先 no_grad 计算
       fused_{t-1}=fusion(cur64_{t-1}, warp(prev64_{t-2}))，再融合当前帧；
       t-2/t-1 分支 detach；部署推理只需缓存上一帧 fused64，不需要重跑上一帧；
     - out_conv 零初始化，初始等价单帧。
  3. **数据增广**：
     - BEV 旋转/缩放/翻转/随机平移（rot ±22.5°、scale 0.95~1.05、
       flip_dx/dy=0.5、tran_lim=[0.3,0.3,0]）；
     - occupancy 体素 GT 使用 r8 的逆映射最近邻重采样（完整 200×200 GT 变换
       后中心裁剪 128×128），检测/占用共享同一 bda；
     - 图像侧增加 photo_metric_distortion（pmd）亮度/对比度/饱和度/色相扰动；
  4. **深度监督**：`depth_loss_weight=0.05`（与官方 FlashOcc 一致）；
  5. **稀有类增强**：检测 head heatmap loss 加入类别权重
     `pts_bbox_head.class_weight`（按稀有类加权，均值归一化到 1）；
     保留 CBGS 类别均衡采样；初始默认使用标准 CenterHead，从 ep1/r1 复制
     共享模块（view transformer / BEV encoder / det head / occ head）。

初始化：`ckpts/ep3_init.pth` 由 tools/build_ep3_init_ckpt.py 生成：
  - img_backbone 使用 MobileNetV4 ImageNet 预训练权重；
  - img_neck 新建随机初始化（通道数变化）；
  - img_view_transformer / img_bev_encoder_* / pts_bbox_head / occ_head 从
    work_dirs/ep1_r1/epoch_20_ema.pth 复制同形状权重（迁移初始化）；
  - shared_temporal_fusion 新模块随机初始化，out_conv 为零。

训练计划：默认 20 epochs，lr=2e-4，第 17 epoch 起降为 2e-5；
可按实际算力/验证曲线缩短（例如 12 epoch + step=[9]）。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep3/r1.py 4 --work-dir work_dirs/ep3_r1

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep3/r1.py \
        work_dirs/ep3_r1/epoch_20_ema.pth val/ep3_r1/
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
    # 图像光度扰动（训练时 50% 概率；当前帧/prev/prev2 独立采样）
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
    # 完整 200x200x16 occ GT；BEVAug 做旋转/缩放/翻转/平移重采样后裁剪 128
    dict(type='LoadOccGTFromFile', crop_size=None),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        occ_rot_scale=True,
        occ_crop_size=128,
        occ_voxel_size=0.4),
    # 深度监督 GT：当前帧 LiDAR 点投影到 6 路相机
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
        with_prev2=True,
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
                      'prev2_img_inputs'])
        ])
]

model = dict(
    type='BEVDetDetOccTemporal',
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
    # bev_encoder 之后的共享 BEV 递归融合（64x64 状态）
    shared_temporal_fusion=dict(
        type='BEVSharedTemporalFusion',
        channels=128,
        hidden_channels=64,
        use_gate=True,
        bev_lower=-51.2,
        bev_upper=51.2,
        feat_interval=0.8,
        state_stride=2),
    # 稀有类 heatmap 权重（按类频率/难度加权，均值在 loss 内归一化到 1）
    pts_bbox_head=dict(
        class_weight=[0.8, 1.0, 2.0, 0.8, 1.8, 0.8, 1.2, 1.5, 1.0, 0.8]),
    depth_loss_weight=0.05)

data = dict(
    # 时序 pipeline 每样本需读取 current/prev/prev2 共 18 张图；6 路线程并行 +
    # 8 个 dataloader worker，避免 CPU 数据加载成为 GPU 瓶颈。
    workers_per_gpu=8,
    train=dict(
        dataset=dict(
            pipeline=train_pipeline,
            with_prev=True,
            with_prev2=True)),
    val=dict(
        pipeline=test_pipeline,
        with_prev=True,
        with_prev2=True),
    test=dict(
        pipeline=test_pipeline,
        with_prev=True,
        with_prev2=True))

load_from = 'ckpts/ep3_init.pth'
# 前 3 个 epoch 时序融合分支被 SequentialControlHook 关闭，shared_temporal_fusion
# 参数暂不参与前向/反传；DDP 默认 find_unused_parameters=False 会报错，必须打开。
find_unused_parameters = True
optimizer = dict(lr=2e-4)
runner = dict(type='EpochBasedRunner', max_epochs=20)
lr_config = dict(step=[16])

# 训练策略：前 3 个 epoch 先关闭时序分支（只跑单帧，快速稳定新
# backbone/FPN/head），epoch 3 起再打开 3 帧递归融合（节省早期约 3x 计算）
custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
        max_keep_ckpts=2),
    dict(type='SequentialControlHook', temporal_start_epoch=2),
]
