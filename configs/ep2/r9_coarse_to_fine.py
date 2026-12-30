# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r9_coarse_to_fine：在 ep2/r8_gru 基础上增加 coarse-to-fine 多尺度
递归时序融合 + 粗层占用辅助监督（r8 → r9 递进）。

相对 ep2/r8_gru 只改 shared_temporal_fusion 配置（其余完全继承）：
  * 32x32 粗层 ConvGRU 状态：在 64x64 cur64 上再 3x3 stride2 下采样
    （覆盖全范围 ±51.2m，3.2m/格，fp32 约 0.5MB），维护更大感受野/更长
    时序的粗粒度 BEV 隐状态；双线性 warp 复用同一 ego/bda 矩阵，按粗网格
    间隔（3.2m）换算索引；首帧 has_prev=0 时粗层隐状态取当前 cur32；
  * 粗层隐状态双线性上采样到 64x64，经 1x1 卷积投影后加到当前 64x64 特征，
    作为细层 ConvGRU 的 top-down 条件（粗→细引导）；
  * 粗层隐状态中心 16x16（±25.6m）经 1x1 卷积预测 16 个高度 x 18 类
    occupancy logits，与 occ GT 8 倍下采样（[:, ::8, ::8, :]）计算 BCE 辅助
    loss（aux_coarse_weight=0.2，训练 log 中为 loss_occ_coarse）；推理/导出
    时该分支不执行（仅训练监督，不增加推理接口）；
  * 递归状态变为 (fine [B,128,64,64], coarse [B,128,32,32]) 二元组，
    检测器 BEVDetDetOccTemporal 已适配递归 detach 与首帧 init_state。

灵感来源：
  - NeuralRecon（AAAI 2021）：coarse-to-fine 粗到细重建 + 粗层监督；
  - BEVNeXt（CVPR 2024）：两阶段 coarse-to-fine decoder 思想，这里移植到
    BEV 时序特征金字塔（32x32 粗层 GRU → 64x64 细层 GRU），全卷积可编译。

训练命令：
    bash tools/dist_train.sh configs/ep2/r9_coarse_to_fine.py 4 \
        --work-dir work_dirs/ep2_r9_coarse_to_fine
"""
_base_ = ['./r8_gru.py']

model = dict(
    shared_temporal_fusion=dict(
        use_coarse_fine=True,
        coarse_stride=2,
        aux_coarse_weight=0.2,
        aux_Dz=16,
        aux_num_classes=18))
