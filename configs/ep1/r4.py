# Copyright (c) Phigent Robotics. All rights reserved.
"""ep1/r4：LSS view transformer 的 depth/context 分支前加 3x3 Conv(256->256) 残差块。

在 r1 基础上只改一处：``LSSViewTransformerOnnx`` 的 1x1 depth_net（在
ONNX 中输出 44 个 depth bin + 64 维 context）之前，增加一个零初始化的
3x3 Conv(256->256) 残差块：
    x = x + Conv3x3(ReLU(x))   # Conv3x3 权重/偏置初始为 0
初始时残差块输出为 0，整个 view transformer 与 r1 完全一致；训练时学习
图像特征的空间上下文后再预测 depth/context。全部为标准算子（Conv/ReLU/Add），
对 NPU 编译友好。

初始化权重：默认从 r1 最终权重 warm-start（depth_pre 残差块零初始化，
其余参数复制 r1 训练后的权重），由 build_ep1_variant_ckpt.py 生成
ckpts/ep1_r1_to_r4.pth。也可用 --base-ckpt ckpts/ep1_onnx_init.pth 从头训练。
"""
_base_ = ['./r1.py']

model = dict(
    img_view_transformer=dict(
        type='LSSViewTransformerOnnx',
        depth_pre_residual=True))

# 默认从 r1 最终训练权重 warm-start 微调（生成命令见 README 第 7.2 节）：
#   python tools/build_ep1_variant_ckpt.py configs/ep1/r4.py \
#       --base-ckpt work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r4.pth
# 如需从 ONNX 权重从头训练完整 20 epoch，把 load_from 改回 ckpts/ep1_init_r4.pth
# 并注释 / 删除下面的 runner 与 lr_config 覆盖即可。
load_from = 'ckpts/ep1_r1_to_r4.pth'

# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x，
# 可按需要调整 max_epochs / step。
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
