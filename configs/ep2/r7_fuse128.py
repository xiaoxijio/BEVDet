# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r7_fuse128：把时序融合状态从 64x64 提高到 128x128（共享 BEV 原分辨率）。

相对 ep2/r1：shared_temporal_fusion.state_stride=1, use_hidden_dw=True。
取消 128->64 下采样/上采样，直接在 128x128 上做 Gather warp + 门控残差；
融合计算量/缓存状态约为 r1 的 4 倍（缓存 128x128x128 fp32 约 8MB），
用于验证高分辨率时序融合是否提升小目标和检测 mAP/NDS（部署需重新评估延迟）。
"""
_base_ = ['./r1.py']

model = dict(
    shared_temporal_fusion=dict(
        state_stride=1,
        use_hidden_dw=True))
