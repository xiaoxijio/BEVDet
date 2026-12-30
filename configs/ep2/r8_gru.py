# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r8_gru：把 ep2/r1 的门控残差融合换成纯卷积 ConvGRU 递归融合。

相对 ep2/r1 只改 shared_temporal_fusion（其余沿用 r1：EfficientNetB0HZ +
ep1/r8 增广、无 depth/class_weight、从 ep1/r8 EMA warm-start、10 epoch）：
  * 用 ConvGRU 单元替换原来的 1x1 门控残差：
      z = sigmoid(conv_z([x, h_a])), r = sigmoid(conv_r([x, h_a]))
      h_tilde = tanh(conv_h([x, r * h_a]))
      h_new = (1 - z) * h_a + z * h_tilde
    其中 h_a = 双线性 Gather warp 后的上一帧隐状态（ego-motion + bda）；
    首帧 has_prev=0 时 h_new = 当前帧 x（等价单帧初始化）；
  * 每个卷积为 1x1 pointwise + depthwise 3x3（无 BN，标准 Conv/Sigmoid/
    Tanh/Mul/Add/Gather，可导出编译）；
  * 递归状态仍为 [B,128,64,64]（fp32 约 2MB），out_conv 零初始化使初始
    forward 严格等价单帧 ep1/r8；加载 ep1/r8 EMA 权重时仅新增 GRU 参数
    缺失（随机初始化）；
  * 细层残差输出 delta = out_conv(h_new - cur64) 双线性上采样回 128x128
    加到当前共享 BEV，检测/占用头接口和缓存大小不变；
  * 训练仍沿用 r1 的 3 帧截断展开（t, t-1, t-2，t-2/t-1 仅 no_grad 构造
    上一帧隐状态）。

灵感来源：
  - NeuralRecon（AAAI 2021）：多帧特征通过 ConvGRU 递归融合为单一隐状态；
  - RecurrentBEV（ECCV 2024）：BEV 空间单状态 ConvGRU 递归融合（TA-GRU /
    RNN-style BP）；这里先采用其门控隐状态更新结构，与现有编译/部署接口
    完全兼容（全 Conv/Gather 标准算子）。

训练命令：
    bash tools/dist_train.sh configs/ep2/r8_gru.py 4 --work-dir work_dirs/ep2_r8_gru
"""
_base_ = ['./r1.py']

model = dict(
    shared_temporal_fusion=dict(
        _delete_=True,
        type='BEVSharedTemporalGRUFusion',
        channels=128,
        bev_lower=-51.2,
        bev_upper=51.2,
        feat_interval=0.8,
        state_stride=2,
        use_dw=True))
