# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r2：图像 neck 换成无 BN 的"残差式" BiFPN（加权双向融合）。

在 r1 基础上只改一处：把 ``img_neck`` 从基础的 CustomFPN（两个 1x1 lateral
-> 上采样相加 -> 单个 3x3 fpn conv）换成 ``BiFPNNeck``（两级 P4/P5 双向
加权融合，重复 ``num_repeats=2`` 次，见 mmdet3d/models/necks/bifpn_neck.py）。
其余模块（backbone、view transformer、BEV encoder、det/occ 头）与 r1 完全一致。

BiFPNNeck 保留原始 CustomFPN 主路径（lateral 1x1 + fpn 3x3 conv，权重与 r1
同名可直接加载），再并联一个 BiFPN 双向融合分支（top-down / bottom-up /
top-down 三个节点/repeat，fast normalized fusion + 3x3 Conv + ReLU），
分支输出经零初始化的 1x1 ``out_proj`` 以残差方式加到主路径上：
    out = fpn_conv(P4 + Up(P5)) + out_proj(BiFPN(P4, P5))
初始时 ``out_proj`` 权重/偏置为 0，因此初始 forward 与 r1 完全一致；
训练时先学习 ``out_proj``，随后 BiFPN 节点学习多尺度融合残差。

注意：第一版 r2 把 r1 的 3x3 fpn conv 权重 ×2 复制到所有 6 个串行节点，
实测激活爆炸（neck 特征 std 65 vs r1 的 3.2、约 53% 被 ReLU 截断），
5 epoch 微调无法收敛；现改为上述零初始化残差 BiFPN，不再重复使用旧卷积
权重做节点初始化（节点使用默认 Kaiming 初始化）。

编译友好：全程无 BN（Conv + bias + ReLU），上采样 bilinear
align_corners=False，下采样 MaxPool2d，全部标准算子，不依赖自定义算子。

初始化权重：默认基座为 r1 训练完成后的权重（work_dirs/ep1_r1/epoch_20.pth），
由 build_ep1_variant_ckpt.py 生成 ckpts/ep1_r1_to_r2.pth：主路径 lateral/fpn
权重直接复制 r1；BiFPN 节点保持默认初始化；out_proj 零初始化（自检）。
也可用 --base-ckpt ckpts/ep1_onnx_init.pth 从 ONNX 初始化权重从头训练。
"""
_base_ = ['./r1.py']

model = dict(
    img_neck=dict(
        type='BiFPNNeck',
        in_channels=[112, 1280],
        out_channels=256,
        num_repeats=2,
        norm_cfg=None,
        act_cfg=dict(type='ReLU'),
        upsample_cfg=dict(mode='bilinear', align_corners=False)))

# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r2.py \
#       --base-ckpt work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r2.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_init_r2.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r2.pth'

# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x，
# 可按需要调整 max_epochs / step。
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
