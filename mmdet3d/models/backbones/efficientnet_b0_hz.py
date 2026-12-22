# Copyright (c) Phigent Robotics. All rights reserved.
"""EfficientNet-B0-HZ（无 SE、ReLU6）backbone，与导出 ONNX 一一对齐。

本模块 1:1 复现 ``bevdet-efficientnetHz-cbgs-relu6.onnx`` 和
``flashocc_opt.onnx`` 中的图像 backbone。ONNX 导出时 BatchNorm 已经折叠进
前一层卷积权重里，因此这里的每个卷积都自带 bias，不再包含 BatchNorm 层。

前向返回：
    x_4: (B*N, 112, 16, 44)  -- block_4 的输出（输入 128x352 时）
    x  : (B*N, 1280, 8, 22)  -- conv_head 的输出（经过 ReLU6 后）
"""
import torch.nn as nn

from ..builder import BACKBONES


class _DepthwiseSeparableConv(nn.Module):
    """第一个 MBConv block（扩展比 1）：dw 3x3 -> ReLU6 -> pw 1x1。"""

    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.conv_dw = nn.Conv2d(
            in_ch, in_ch, kernel, stride=1, padding=kernel // 2,
            groups=in_ch, bias=True)
        self.conv_pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.conv_dw(x))
        x = self.conv_pw(x)
        return x


class _InvertedResidual(nn.Module):
    """MBConv6：ReLU6、无 SE、线性投影（与 ONNX 对齐）。"""

    def __init__(self, in_ch, out_ch, mid_ch, kernel, stride, residual):
        super().__init__()
        self.residual = residual
        self.conv_pw = nn.Conv2d(in_ch, mid_ch, 1, bias=True)
        self.conv_dw = nn.Conv2d(
            mid_ch, mid_ch, kernel, stride=stride, padding=kernel // 2,
            groups=mid_ch, bias=True)
        self.conv_pwl = nn.Conv2d(mid_ch, out_ch, 1, bias=True)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        shortcut = x
        x = self.act(self.conv_pw(x))
        x = self.act(self.conv_dw(x))
        x = self.conv_pwl(x)
        if self.residual:
            x = x + shortcut
        return x


@BACKBONES.register_module()
class EfficientNetB0HZ(nn.Module):
    """优化版 BEVDet / FlashOCC ONNX 使用的 EfficientNet-B0 backbone。

    ``pretrained`` 仅为配置兼容而保留；权重由
    ``tools/build_onnx_init_ckpt.py`` 从两个 ONNX 初始化。
    """

    def __init__(self, pretrained=None, act_layer='relu6'):
        super().__init__()
        self.pretrained = pretrained
        self.stem = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=True)
        self.act = nn.ReLU6(inplace=True)
        # 共 16 个 block，顺序与 ONNX 图一致
        self.blocks = nn.ModuleList([
            # block 0：32 -> 16，dw 3x3 s1
            _DepthwiseSeparableConv(32, 16, kernel=3),
            # stage 1 (24)：16 -> 24 s2，24 -> 24
            _InvertedResidual(16, 24, 96, 3, 2, False),
            _InvertedResidual(24, 24, 144, 3, 1, True),
            # stage 2 (40)：24 -> 40 s2，40 -> 40 (k5)
            _InvertedResidual(24, 40, 144, 5, 2, False),
            _InvertedResidual(40, 40, 240, 5, 1, True),
            # stage 3 (80)：40 -> 80 s2，80x2 (k3)
            _InvertedResidual(40, 80, 240, 3, 2, False),
            _InvertedResidual(80, 80, 480, 3, 1, True),
            _InvertedResidual(80, 80, 480, 3, 1, True),
            # stage 4 (112)：80 -> 112，112x2 (k5)
            _InvertedResidual(80, 112, 480, 5, 1, False),
            _InvertedResidual(112, 112, 672, 5, 1, True),
            _InvertedResidual(112, 112, 672, 5, 1, True),
            # stage 5 (192)：112 -> 192 s2，192x3 (k5)
            _InvertedResidual(112, 192, 672, 5, 2, False),
            _InvertedResidual(192, 192, 1152, 5, 1, True),
            _InvertedResidual(192, 192, 1152, 5, 1, True),
            _InvertedResidual(192, 192, 1152, 5, 1, True),
            # 最后一个 block (320)：192 -> 320 (k3)
            _InvertedResidual(192, 320, 1152, 3, 1, False),
        ])
        self.conv_head = nn.Conv2d(320, 1280, 1, bias=True)

    def forward(self, x):
        x = self.act(self.stem(x))
        x_4 = None
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx == 10:
                # block_4 的输出（112 通道，16x44），供 img_neck 使用
                x_4 = x
        x = self.act(self.conv_head(x))
        return x_4, x
