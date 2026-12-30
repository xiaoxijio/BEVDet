# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3/r8：2 帧时序 + 128×128 直接轻量融合（验证你提出的融合思路）。

在 ep3/r7（2 帧、64x64 状态融合）基础上把融合分辨率提升到共享 BEV 原分辨率
128x128：
  - 不再对 128x128 共享 BEV 做 stride2 下采样，直接对上一帧单帧 shared128
    做 ego-motion+bda 的 Gather 双线性 warp；
  - 融合分支：concat(curr128, warp(prev128)) 256ch
      -> 1x1 Conv(256->64) -> (optional) depthwise 3x3 hidden 残差
      -> ReLU -> 1x1 Conv(64->128) * sigmoid(gate)
    门控零初始化残差加回当前 shared128；初始严格等价单帧/r7 初始化；
  - 缓存状态变为 128x128x128（fp32 8MB，之前 64x64x128 是 2MB）；
  - 仅 2 帧（with_prev2=False），只加载 current+prev 12 张图；
  - 从 ep3/r1 EMA 初始化（融合 1x1 卷积/backbone/head 等同名同形状全部拷贝，
    down_dw/down_pw 不再使用；新增 hidden_dw 零初始化），微调 10 epoch。

注意：128x128 warp + 融合相比 64x64 大约 4 倍融合计算量，板端 <100ms 需实测；
推理缓存为上一帧单帧 shared128（8MB）。

训练命令：
    bash tools/dist_train.sh configs/ep3/r8_fuse128.py 4 \
        --work-dir work_dirs/ep3_r8_fuse128

验证命令：
    python ep1_tools/validate_ckpt.py configs/ep3/r8_fuse128.py \
        work_dirs/ep3_r8_fuse128/epoch_10_ema.pth val/ep3_r8/
"""
_base_ = ['./r7_temporal2.py']

model = dict(
    img_backbone=dict(pretrained=None),
    shared_temporal_fusion=dict(
        type='BEVSharedTemporalFusion',
        channels=128,
        hidden_channels=64,
        use_gate=True,
        bev_lower=-51.2,
        bev_upper=51.2,
        feat_interval=0.8,
        state_stride=1,
        use_hidden_dw=True))

load_from = 'ckpts/ep3_r8_init.pth'
