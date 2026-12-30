# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r2_fusion_dw：在 ep2/r1 时序融合分支增加轻量 3x3 空间上下文（depthwise 残差）。

相对 ep2/r1 只改融合模块：shared_temporal_fusion.use_hidden_dw=True，在
1x1 fuse_conv 后加一个零初始化 depthwise 3x3 残差，增强融合分支的空间建模能力
（标准 Conv/ReLU/Add，不改变缓存状态尺寸和推理接口）。
"""
_base_ = ['./r1.py']

model = dict(
    shared_temporal_fusion=dict(use_hidden_dw=True))
