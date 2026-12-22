# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r2：BEVPoolv2（官方 CUDA 算子）训练变体。

与 r1.py 的唯一区别是 view transformer 使用官方 ``LSSViewTransformer``：
  * voxel pooling 走 ``mmdet3d/ops/bev_pool_v2`` 的 CUDA 算子
    （QuickCumsumCuda / bev_pool_v2_ext，即 BEVPoolv2）：
    先由 ``voxel_pooling_prepare_v2`` 计算每个深度点的索引 ranks，再由 CUDA
    kernel 直接按索引 gather depth/feat 并累加到 BEV 网格，不显式生成
    ``[B, N, C, D, H, W]`` 的视锥体大张量，显存更省、训练更快；
  * 其余模块（EfficientNetB0HZ / CustomFPN / CustomResNetONNX / FPN_LSS /
    CenterHead / BEVOCCHead2D）、几何、数据、优化器设置全部继承 r1.py。

注意：
  * r2 使用自定义 CUDA 算子，不能直接导出/编译到 NPU；需要部署时用同一份
    checkpoint 在 r1.py 的结构下（标准算子 pooling）导出即可，两者只有
    ``img_view_transformer`` 的实现类型不同，权重 key 完全一致（都只有
    ``depth_net.*``）。
  * 训练时保持 ``accelerate=False``（默认）：每帧图像增广和 BEV 翻转增广都会
    改变投影几何，不能缓存第一批的 ranks；``accelerate=True`` 只适用于固定
    外参/无增广的推理场景。
  * 需要 bevdet 环境里已编译好 ``mmdet3d.ops.bev_pool_v2`` CUDA 扩展。
"""
_base_ = ['./r1.py']

model = dict(
    img_view_transformer=dict(
        type='LSSViewTransformer',
    ),
)
