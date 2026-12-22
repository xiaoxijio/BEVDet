# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r6：图像 neck 的 out_channels 从 256 加宽到 320。

在 r1 基础上只改一处：``img_neck``（CustomFPN）的 ``out_channels`` 从 256
改为 320，同时 ``img_view_transformer.in_channels`` 相应改为 320（1x1
depth_net 的输入通道变为 320，输出仍为 44+64=108 通道，几何/深度 bin 不变）。
其余模块（backbone、depth_net 后面的结构、BEV encoder、det/occ 头）与 r1
完全一致。加宽后的通道全部为标准 Conv+ReLU，仍需后续导出/编译验证速度。

初始化权重采用零填充方式保持初始 forward 与 r1 完全一致：
  * lateral 1x1 conv：旧权重 [256, in] 放到新张量 [320, in] 的前 256 个输出
    通道，多出的 64 个输出通道（含 bias）补 0；
  * fpn conv：[256, 256, 3, 3] 放到 [320, 320, 3, 3] 左上角，多出的输入/
    输出通道补 0；
  * depth_net：[108, 256, 1, 1] 放到 [108, 320, 1, 1] 的前 256 个输入通道，
    多出的 64 个输入通道权重补 0。
因此初始时新增 64 个通道恒为 0，网络输出与 r1 完全等价。

初始化权重：默认从 r1 最终权重 warm-start，由 build_ep1_variant_ckpt.py
把 r1 训练后的权重按上述零填充方式嵌入 320 通道结构，生成
ckpts/ep1_r1_to_r6.pth。也可用 --base-ckpt ckpts/ep1_onnx_init.pth 从头训练。
"""
_base_ = ['./r1.py']

model = dict(
    img_neck=dict(out_channels=320),
    img_view_transformer=dict(in_channels=320))

# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r6.py \
#       --base-ckpt work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r6.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_init_r6.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r6.pth'

# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x，
# 可按需要调整 max_epochs / step。
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
