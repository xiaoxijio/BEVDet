# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r1：单帧 检测 + 占用预测 联合模型（BEVDet + FlashOCC）。

r1 = ONNX 对齐版：view transformer 使用 ``LSSViewTransformerOnnx``，voxel
pooling 用标准算子实现（与两个优化 ONNX 的计算方式一致，不依赖自定义 CUDA
算子，对编译/导出最友好）。内部已做等价优化：先按 ranks 选出有效点的
depth/feat 再相乘，并在转置后的 (C, N_kept) 布局上沿最后一维 cumsum。


把两个优化后的 ONNX 模型合并为一个网络：
  * bevdet-efficientnetHz-cbgs-relu6.onnx  （检测头 + 检测几何/数据设置）
  * flashocc_opt.onnx                      （占用头 + 共享主干）
单输入 [B*6, 3, 256, 704] 图像，两个输出：det（6 个特征图，覆盖 ±51.2m
全范围）和 occ（128x128x16，18 类，覆盖中心 ±25.6m、0.4m 网格）。

说明：
  * 共享主干（EfficientNetB0HZ + CustomFPN + LSS view transformer +
    BEV encoder）与 bevdet-efficientnetHz-cbgs-relu6.onnx 数学等价：
    x/y [-51.2, 51.2] @ 0.8m（128x128），z [-5, 3]，depth [1, 60]（59 个 bin），
    BEV 特征 128 通道；这样检测分支可以直接使用 BEVDet ONNX 的
    主干 + 检测头权重，恢复全范围检测 mAP。
  * 所有模块都是无 BN（Conv + bias）结构，可直接加载 ONNX 中已折叠 BN 的
    权重，同时保证训练图与部署图一致。
  * 检测头/bbox coder 使用全范围 0.8m 网格
    （out_size_factor=8，voxel_size=[0.1, 0.1]，pc_range [-51.2, 51.2]）。
  * 占用分支从共享 BEV 特征中心裁 ±25.6m（64x64@0.8m）并双线性上采样到
    128x128 后送入 occ_head；occ 头权重来自 flashocc_opt.onnx，occ GT 仍为
    中心裁剪的 128x128@0.4m（LoadOccGTFromFile(crop_size=128)）。
  * 使用 CBGS 类别均衡采样；关闭 BDA 旋转/缩放增广，因为占用 GT 只能跟随翻转。
  * 不启用 LiDAR depth 监督（与两个 ONNX 权重的训练方式一致）。
  * 初始化权重生成方式：
        python tools/build_onnx_init_ckpt.py \
            configs/ep1/r1.py \
            --out ckpts/ep1_onnx_init.pth
    训练时由下面的 ``load_from`` 自动加载。
"""
_base_ = ['../_base_/default_runtime.py']


point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
# nuScenes 检测通常使用 10 个类别
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

data_config = {
    'cams': [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    'Ncams':
    6,
    'input_size': (256, 704),
    'src_size': (900, 1600),

    # 增广
    'resize': (-0.06, 0.11),
    'rot': (-5.4, 5.4),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

# 共享 BEV 几何：与 bevdet-efficientnetHz-cbgs-relu6.onnx / 官方 BEVDet 一致
# x/y ±51.2m，128x128 网格（0.8m/格），depth 59 bins；检测全范围 ±51.2m。
# 占用分支在 forward 中从共享 BEV 特征中心裁 ±25.6m（64x64@0.8m），
# 再双线性上采样到 128x128 送入 occ_head，对应原有 128x128@0.4m 的 occ GT。
grid_config = {
    'x': [-51.2, 51.2, 0.8],       # 128 个网格，0.8m/格
    'y': [-51.2, 51.2, 0.8],       # 128 个网格，0.8m/格
    'z': [-5.0, 3.0, 8.0],         # 高度范围 8m（Z=1）
    'depth': [1.0, 60.0, 1.0],     # 59 个深度 bin（与 BEVDet ONNX 一致）
}

# 检测 bbox coder：out_size_factor * voxel_size = 每个特征格 0.8m
# 1024 * 0.1 = 102.4m 网格 -> 1024 / 8 = 128 输出特征图
voxel_size = [0.1, 0.1, 0.2]
out_size_factor = 8

numC_Trans = 64

model = dict(
    type='BEVDetDetOcc',
    img_backbone=dict(
        type='EfficientNetB0HZ',
        pretrained=None,
    ),
    img_neck=dict(
        type='CustomFPN',
        in_channels=[112, 1280],
        out_channels=256,
        num_outs=1,
        start_level=0,
        out_ids=[0],
        upsample_cfg=dict(mode='bilinear', align_corners=False)),
    img_view_transformer=dict(
        type='LSSViewTransformerOnnx',
        grid_config=grid_config,
        input_size=data_config['input_size'],
        in_channels=256,
        out_channels=numC_Trans,
        sid=False,
        collapse_z=True,
        downsample=16),
    img_bev_encoder_backbone=dict(
        type='CustomResNetONNX',
        numC_input=numC_Trans,
        num_channels=[numC_Trans * 2, numC_Trans * 4, numC_Trans * 8]),
    img_bev_encoder_neck=dict(
        type='FPN_LSS',
        in_channels=numC_Trans * 8 + numC_Trans * 2,
        out_channels=128,
        channels_factor=1,
        norm_cfg=None,
        align_corners=False),
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=128,
        tasks=[
            dict(num_class=10, class_names=class_names),
        ],
        common_heads=dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        share_conv_channel=64,
        norm_cfg=None,
        bias=True,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            pc_range=point_cloud_range[:2],
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            max_num=500,
            score_threshold=0.1,
            out_size_factor=out_size_factor,
            voxel_size=voxel_size[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead',
            init_bias=-2.19,
            final_kernel=3,
            norm_cfg=None,
            bias=True),
        loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
    occ_head=dict(
        type='BEVOCCHead2D',
        in_dim=128,
        out_dim=128,
        Dz=16,
        use_mask=True,
        num_classes=18,
        use_predicter=True,
        class_balance=False,
        loss_occ=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            ignore_index=255,
            loss_weight=1.0),
    ),
    occ_loss_weight=1.0,
    # 占用分支的 BEV 输入处理：从 128x128（±51.2m, 0.8m）中心裁出 64x64
    # （±25.6m, 0.8m），再双线性上采样到 128x128（0.4m 输出网格）送入 occ_head；
    # GT 仍使用 LoadOccGTFromFile(crop_size=128) 的 128x128@0.4m 标签。
    occ_bev_crop_size=64,
    occ_bev_resize_size=128,
    # 模型训练和测试配置
    train_cfg=dict(
        pts=dict(
            point_cloud_range=point_cloud_range,
            grid_size=[1024, 1024, 40],
            voxel_size=voxel_size,
            out_size_factor=out_size_factor,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2])),
    test_cfg=dict(
        pts=dict(
            pc_range=point_cloud_range[:2],
            post_center_limit_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 12, 10, 1, 0.85, 0.175],
            score_threshold=0.1,
            out_size_factor=out_size_factor,
            voxel_size=voxel_size[:2],
            pre_max_size=1000,
            post_max_size=500,
            # Scale-NMS
            nms_type=['rotate'],
            nms_thr=[0.2],
            nms_rescale_factor=[[1.0, 0.7, 0.7, 0.4, 0.55,
                                 1.1, 1.0, 1.0, 1.5, 3.5]])))

# 数据
dataset_type = 'NuScenesDatasetOccpancy'
data_root = 'data/nuscenes/'
file_client_args = dict(backend='disk')

# 占用 GT 无法跟随 BEV 旋转/缩放，因此只开启翻转增广
bda_aug_conf = dict(
    rot_lim=(-0.0, 0.0),
    scale_lim=(1.0, 1.0),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
    # 中心裁剪 200x200 -> 128x128，与 0.4m 近场网格对应
    dict(type='LoadOccGTFromFile', crop_size=128),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=class_names),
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

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

share_data_config = dict(
    type=dataset_type,
    data_root=data_root,
    classes=class_names,
    modality=input_modality,
    stereo=False,
    filter_empty_gt=False,
    img_info_prototype='bevdet',
)

test_data_config = dict(
    pipeline=test_pipeline,
    ann_file=data_root + 'bevdetv3-nuscenes_infos_val.pkl')

data = dict(
    samples_per_gpu=16,
    workers_per_gpu=4,
    train=dict(
        type='CBGSDataset',
        dataset=dict(
            data_root=data_root,
            ann_file=data_root + 'bevdetv3-nuscenes_infos_train.pkl',
            pipeline=train_pipeline,
            classes=class_names,
            test_mode=False,
            use_valid_flag=True,
            # kitti 和 nuscenes 数据集使用 box_type_3d='LiDAR'，
            # sunrgbd 和 scannet 数据集使用 box_type_3d='Depth'
            box_type_3d='LiDAR')),
    val=test_data_config,
    test=test_data_config)

for key in ['val', 'test']:
    data[key].update(share_data_config)
data['train']['dataset'].update(share_data_config)

# 优化器
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[20])
runner = dict(type='EpochBasedRunner', max_epochs=20)

custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
        # 只保留最近 2 轮的 EMA 权重 epoch_*_ema.pth
        max_keep_ckpts=2,
    ),
]

# 由两个 ONNX 生成的初始化权重：
#   python tools/build_onnx_init_ckpt.py configs/ep1/r1.py
load_from = 'ckpts/ep1_onnx_init.pth'
# fp16 = dict(loss_scale='dynamic')
# 只保留最后 1 轮普通权重 epoch_N.pth（最新一轮），EMA 保留最近 2 轮
checkpoint_config = dict(interval=1, max_keep_ckpts=1)
