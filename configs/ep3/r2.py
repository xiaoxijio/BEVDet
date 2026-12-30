# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r2：在 ep3/r1 基础上换用轻量 depthwise-separable 检测头。

检测头改动（CenterHead + SeparateHead）：
  * shared_conv 用 Conv1x1(128->64) + ReLU + depthwise-separable 3x3 残差块，
    替代 128x128 特征图上的 128->64 3x3 ConvModule；
  * 每个任务分支 SeparateHead 用 depthwise 3x3 + pointwise 1x1 + ReLU 的
    _DSConvBlock 替代 64->64 3x3 ConvModule，最后用 1x1 卷积输出各类别；
  * 参数量/计算量明显降低（Det head 约 4.3 万 vs 标准约 30.7 万参数，
    128x128 上 3x3 卷积 MACs 约降低 8 倍），同时保留空间 3x3 感受野和
    更深残差结构；全部无 BN、标准 Conv（groups 深度卷积）/ReLU/Add 算子，
    对 NPU 编译友好；
  * 其余 backbone/neck/时序融合/数据增广/类别权重与 ep3/r1 一致；
    同样不包含 depth 监督。

检测头结构改变后不能从 r1 加载检测头权重，初始化文件
`ckpts/ep3_init_dwsep.pth` 由 tools/build_ep3_init_ckpt.py 生成（其余共享
模块仍复制 r1，检测头随机初始化并设 heatmap init_bias=-2.19）。

训练命令：
    bash tools/dist_train.sh configs/ep3/r2.py 4 --work-dir work_dirs/ep3_r2
"""
_base_ = ['./r1.py']

model = dict(
    pts_bbox_head=dict(
        separate_head=dict(use_dw_sep=True)))

load_from = 'ckpts/ep3_init_dwsep.pth'
