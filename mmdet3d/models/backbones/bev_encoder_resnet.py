# Copyright (c) Phigent Robotics. All rights reserved.
"""BEV encoder 使用的无 BN CustomResNet，与优化后的 ONNX 对齐。

ONNX 图中保存的是折叠 BatchNorm 之后的 BasicBlock：
    Conv3x3(bias) -> ReLU -> Conv3x3(bias) -> (+ downsample Conv3x3(bias)) -> ReLU
本文件保持与 ``CustomResNet`` 相同的结构和权重 key 命名
（``layers.{stage}.{block}.downsample``）。
"""
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from ..builder import BACKBONES


class _BasicBlockNoBN(nn.Module):

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1,
            bias=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


@BACKBONES.register_module()
class CustomResNetONNX(nn.Module):
    """与 ONNX 中 ``img_bev_encoder_backbone`` 对应的 BEV encoder backbone。"""

    def __init__(self,
                 numC_input,
                 num_layer=[2, 2, 2],
                 num_channels=None,
                 stride=[2, 2, 2],
                 backbone_output_ids=None,
                 with_cp=False):
        super().__init__()
        assert len(num_layer) == len(stride)
        num_channels = [numC_input * 2 ** (i + 1) for i in range(len(num_layer))] \
            if num_channels is None else num_channels
        self.backbone_output_ids = range(len(num_layer)) \
            if backbone_output_ids is None else backbone_output_ids
        layers = []
        curr_numC = numC_input
        for i in range(len(num_layer)):
            layer = [
                _BasicBlockNoBN(
                    curr_numC,
                    num_channels[i],
                    stride=stride[i],
                    downsample=nn.Conv2d(
                        curr_numC, num_channels[i], 3, stride[i], 1, bias=True))
            ]
            curr_numC = num_channels[i]
            layer.extend([
                _BasicBlockNoBN(curr_numC, num_channels[i])
                for _ in range(num_layer[i] - 1)
            ])
            layers.append(nn.Sequential(*layer))
        self.layers = nn.Sequential(*layers)
        self.with_cp = with_cp

    def forward(self, x):
        feats = []
        x_tmp = x
        for lid, layer in enumerate(self.layers):
            if self.with_cp:
                x_tmp = checkpoint.checkpoint(layer, x_tmp)
            else:
                x_tmp = layer(x_tmp)
            if lid in self.backbone_output_ids:
                feats.append(x_tmp)
        return feats
