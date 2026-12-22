# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r5：图像 neck 的每个 lateral 1x1 卷积后加一个 3x3 Conv 残差卷积。

在 r1 基础上只改一处：``img_neck``（CustomFPN）开启
``use_lateral_res_conv=True``，在两个 lateral_convs（112->256、1280->256，
1x1）之后各加一个零初始化的 3x3 Conv(256->256) 残差：
    lat = lat + Conv3x3(ReLU(lat))   # Conv3x3 权重/偏置初始为 0
初始时等价于原 CustomFPN（forward 完全一致）；训练时增强 lateral 特征的
空间邻域表达能力。全部为标准算子（Conv/ReLU/Add），编译友好。

初始化权重：默认从 r1 最终权重 warm-start（lateral_res_convs 零初始化，
其余参数复制 r1 训练后的权重），由 build_ep1_variant_ckpt.py 生成
ckpts/ep1_r1_to_r5.pth。也可用 --base-ckpt ckpts/ep1_onnx_init.pth 从头训练。
"""
_base_ = ['./r1.py']

model = dict(img_neck=dict(use_lateral_res_conv=True))

# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r5.py \
#       --base-ckpt work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r5.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_init_r5.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r5.pth'

# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x，
# 可按需要调整 max_epochs / step。
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
