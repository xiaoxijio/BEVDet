# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r1：在 ep1/r1 单帧检测+占用联合模型上加入共享 BEV 特征级时序融合。

核心设计（详见 mmdet3d/models/necks/temporal_fusion.py）：
  * 缓存/使用的上一帧特征为 view transformer 输出、bev_encoder 之前的
    64 通道 raw BEV（128x128）；训练时上一帧图像在 model 内 no_grad 前向
    得到上一帧 raw BEV（与部署端缓存上一帧单帧 BEV 的语义一致，不跨帧反传）。
  * 用当前帧/上一帧 ego2global 计算 ego-motion，并结合当前帧 BEV 增广矩阵
    bda，把上一帧 raw BEV 对齐到当前帧增强坐标系。
  * 双线性 warp 使用标准算子（Gather + 四角权重乘加），不依赖 grid_sample /
    deformable attention，方便后续 ONNX/NPU 导出。
  * 融合：Concat(curr, warp(prev)) -> 1x1 Conv -> ReLU -> 1x1 Conv -> sigmoid
    门控 -> 零初始化残差加到 curr raw BEV；初始 out_conv=0，因此加载 r1 权重
    后初始 forward 与单帧 r1 完全等价。
  * 融合后的 raw BEV 过原有共享 bev_encoder，得到 128 通道共享 BEV 特征，
    再同时送入检测头与占用头（一份时序特征两个任务共享）。
  * 首帧没有上一帧时 has_prev=0，残差乘 0，退化为单帧 r1。

数据与时序：
  * 数据集使用 NuScenesDatasetOccpancy(with_prev=True)：根据当前样本在
    scene 内的前一个关键帧 index 取上一帧 info（含相机图像、sensor2ego、
    ego2global 外参）；当前帧和上一帧使用同一套图像增广参数及同一份 bda。
  * 训练仍保留 CBGSDataset（类别均衡，控制与 r1 的对比；因为每个样本通过
    原始 index 独立取自己的上一帧，CBGS 的重采样/随机顺序不会破坏时序配对）。
    如果要做“去掉 CBGS”的消融，把 data.train 的 dataset 直接换成
    NuScenesDatasetOccpancy 并保留 with_prev=True 即可，无需改代码。
  * 增广保持 ep1/r1 的 bda_aug_conf（只翻转、rot=0、scale=1）：占用体素 GT
    只能跟随翻转；时序 warp 已显式考虑 bda，翻转与上一帧 BEV 对齐一致。

初始化与训练：
  * 从 ep1/r1 最终 EMA 权重 warm-start（缺失的 temporal_fusion 新参数保持
    配置中的默认初始化，其中 out_conv 为零初始化）。
  * 先跑 5 epochs，lr=2e-4，第 5 epoch 降为 2e-5（与 r2~r7 微调配置一致）；
    可按验证结果调整 max_epochs / lr / 是否冻结部分共享参数。

训练命令（4 卡，bevdet 环境）：
    bash tools/dist_train.sh configs/ep3/r1.py 4 --work-dir work_dirs/ep3_r1

验证命令（需等权重生成）：
    python ep1_tools/validate_ckpt.py configs/ep3/r1.py \
        work_dirs/ep3_r1/epoch_5_ema.pth val/ep3_r1/
"""
_base_ = ['../ep1/r1.py']

# 以下变量用于覆盖 train_pipeline/test_pipeline（mmcv 1.7 子配置无法直接
# 引用父配置变量，因此按 ep1/r1 复制一份）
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
    rot_lim=(-0.0, 0.0),
    scale_lim=(1.0, 1.0),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)
file_client_args = dict(backend='disk')

train_pipeline = [
    dict(
        type='PrepareTemporalImageInputs',
        is_train=True,
        data_config=data_config),
    dict(type='LoadAnnotations'),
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
            'img_inputs', 'prev_img_inputs', 'gt_bboxes_3d', 'gt_labels_3d',
            'voxel_semantics', 'mask_lidar', 'mask_camera'
        ])
]

test_pipeline = [
    dict(type='PrepareTemporalImageInputs', data_config=data_config),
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
                keys=['points', 'img_inputs', 'prev_img_inputs'])
        ])
]

model = dict(
    type='BEVDetDetOccTemporal',
    temporal_fusion=dict(
        type='BEVTemporalFusion',
        channels=64,
        hidden_channels=64,
        use_gate=True,
        bev_x_range=(-51.2, 51.2, 0.8),
        bev_y_range=(-51.2, 51.2, 0.8)))

# 保留 CBGSDataset（with_prev 传给内层 NuScenesDatasetOccpancy）。
# data.val/test 也使用时序 pipeline 以加载上一帧图像/外参。
data = dict(
    train=dict(
        dataset=dict(
            pipeline=train_pipeline,
            with_prev=True)),
    val=dict(
        pipeline=test_pipeline,
        with_prev=True),
    test=dict(
        pipeline=test_pipeline,
        with_prev=True))

# 从 ep1/r1 最终 EMA 权重 warm-start；temporal_fusion 新参数缺失，保持零初始化
load_from = 'work_dirs/ep1_r1/epoch_20_ema.pth'
optimizer = dict(lr=2e-4)
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
