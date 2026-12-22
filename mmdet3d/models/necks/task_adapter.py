# Copyright (c) Phigent Robotics. All rights reserved.
"""任务分支的轻量残差 adapter（r3 配置使用）。

检测头和占用头共享同一份 BEV 特征图，各自先过一个轻量的 3x3 Conv 残差
adapter 再送入各自的任务头：

    out = x + Conv3x3(ReLU(x))

Conv 权重/偏置零初始化，因此训练初始时 adapter 为恒等映射，初始 forward
与不加 adapter 的 r1 完全一致；训练过程中残差分支学习各自任务需要的特征
调整。全部为标准算子（Conv/ReLU/Add），对 NPU 编译友好。
"""
import torch.nn as nn
from mmcv.runner import BaseModule

from ..builder import NECKS


@NECKS.register_module()
class TaskResidualAdapter(BaseModule):

    def __init__(self, channels=128, init_cfg=None):
        super(TaskResidualAdapter, self).__init__(init_cfg=init_cfg)
        self.act = nn.ReLU(inplace=False)
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=True)
        # 零初始化残差分支，保证初始为恒等映射
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def init_weights(self):
        super(TaskResidualAdapter, self).init_weights()
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return x + self.conv(self.act(x))
