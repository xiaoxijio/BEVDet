# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r3：检测 / 占用两个任务头前各加 1 个轻量 3x3 Conv 残差 adapter。

在 r1 基础上只改一处：共享 BEV 特征图同时送入两个任务分支，各分支先过
一个 ``TaskResidualAdapter``（out = x + Conv3x3(ReLU(x))，3x3 Conv 零初始化）
再进入各自任务头：
  * det_adapter: 128 -> 128，送入 pts_bbox_head（CenterHead）
  * occ_adapter: 128 -> 128，送入 occ_head（BEVOCCHead2D）
初始时 adapter 为恒等映射，forward 与 r1 完全一致；训练时两个分支分别学习
各自需要的 BEV 特征调整。全部为标准算子（Conv/ReLU/Add），编译友好。

初始化权重：默认从 r1 最终权重 warm-start（adapter 零初始化，其余参数
复制 r1 训练后的权重），由 build_ep1_variant_ckpt.py 生成 ckpts/ep1_r1_to_r3.pth。
也可用 --base-ckpt ckpts/ep1_onnx_init.pth 从 ONNX 初始化权重从头训练。
"""
_base_ = ['./r1.py']

model = dict(
    det_adapter=dict(type='TaskResidualAdapter', channels=128),
    occ_adapter=dict(type='TaskResidualAdapter', channels=128))

# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r3.py \
#       --base-ckpt work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r3.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_init_r3.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r3.pth'

# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x，
# 可按需要调整 max_epochs / step。
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
