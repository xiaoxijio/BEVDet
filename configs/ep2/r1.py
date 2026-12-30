# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r1：在 ep1/r8 基础上加入共享 BEV 递归时序融合（只用上一帧融合 BEV）。

设计（参考 BEVDet4D / BEVFormer 的思路，但全部使用编译友好的标准算子）：
  1. 基础沿用 ep1/r8：EfficientNetB0HZ + FPN [112,1280]，BEV 旋转 ±22.5° /
     缩放 0.95~1.05 / 翻转增广，occupancy 体素 GT 同步逆映射重采样；
     无 depth 监督、无 class_weight、无 PMD/GridMask（保持干净对比）。
  2. 时序融合放在共享 bev_encoder 之后（BEVSharedTemporalFusion）：
       shared_curr [B,128,128,128] -> 卷积下采样 cur64 [B,128,64,64]
       上一帧融合状态 prev_fused64 [B,128,64,64]（唯一递归状态）
       aligned64 = Gather 双线性 warp(prev_fused64, ego-motion + bda)
       delta64 = gate_fusion(cur64, aligned64)（零初始化输出卷积）
       fused64 = cur64 + mask * delta64      # 缓存给下一帧（只缓存这一份）
       shared_out = shared_curr + upsample(delta64)
     * 融合输入只包含“上一帧融合后的 BEV 状态”，不做多帧拼接/长期 memory；
     * 双线性 warp 用 Floor/Clamp/Gather + 四角权重乘加，不使用 grid_sample；
     * 首帧 has_prev=0 时残差为 0，初始严格等价单帧。
  3. 训练用 3 帧截断展开（t, t-1, t-2）：t-2 和 t-1 帧只做 no_grad 前向，
     先用 prev+prev2 构造上一帧融合状态 fused_{t-1}（detach），再融合当前帧；
     t-2 只是为了构造上一帧递归状态，推理/部署不需要它，只缓存 fused64。
  4. 初始化：从 ep1/r8 最终 EMA 权重 warm-start
     （work_dirs/ep1/ep1_r8/epoch_10_ema.pth）；新增的
     shared_temporal_fusion 参数缺失，但 out_conv 零初始化，初始输出严格
     等于 ep1/r8 单帧模型。
  5. 训练计划：10 epoch，lr=1e-4，step=[8]；CBGS；4 卡训练。

训练命令：
    bash tools/dist_train.sh configs/ep2/r1.py 4 --work-dir work_dirs/ep2_r1

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep2/r1.py \
        work_dirs/ep2_r1/epoch_10_ema.pth val/ep2_r1/
"""
_base_ = ['../ep1/r8.py']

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
                      'prev2_img_inputs'],
                optional_keys=['prev_img_inputs', 'prev2_img_inputs'])
        ])
]

model = dict(
    type='BEVDetDetOccTemporal',
    shared_temporal_fusion=dict(
        type='BEVSharedTemporalFusion',
        channels=128,
        hidden_channels=64,
        use_gate=True,
        bev_lower=-51.2,
        bev_upper=51.2,
        feat_interval=0.8,
        state_stride=2))

data = dict(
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

load_from = 'work_dirs/ep1/ep1_r8/epoch_10_ema.pth'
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
    # 每个 epoch 保存完 EMA 权重后自动做全量 val（检测 mAP/NDS + 占用 mIoU），
    # 结果写到 val/<work_dir 相对 work_dirs 路径>/epoch_<N>/（如
    # val/ep2/r1/epoch_3/validate_epoch_3_ema.json）。分布式训练仅 rank0 评估，
    # 其余 rank 在 barrier 等待；interval/workers/out_dir 可按需调整。
    dict(
        type='PerEpochValidateHook',
        priority='LOW',
        interval=1,
        checkpoint='ema',
        workers=2),
]
