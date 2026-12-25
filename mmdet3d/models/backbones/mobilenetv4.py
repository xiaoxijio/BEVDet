# Copyright (c) Phigent Robotics. All rights reserved.
"""MobileNetV4-Conv-Medium backbone（timm 权重兼容，BN 可折叠）。

实现与 timm 的 ``mobilenetv4_conv_medium.e500_r256_in1k`` 结构/命名一致：
  * stem: Conv3x3 s2 32 + BN + ReLU
  * blocks.0: EdgeResidual (FusedIB) 32->48 s2
  * blocks.1: UniversalInvertedResidual x2, 48->80 s2
  * blocks.2: UniversalInvertedResidual x8, 80->160 s2
  * blocks.3: UniversalInvertedResidual x11, 160->256 s2
  * blocks.4: ConvBnAct 1x1 256->960 (stride1)
默认输出 stage2（160ch, 1/16）和 stage4（960ch, 1/32），可直接接入
CustomFPN（in_channels=[160, 960]）。

说明：
  * 训练时保留 BatchNorm（MobileNetV4 预训练权重的标准用法）；
  * 部署/导出前可调用 ``backbone.fuse_bn()`` 将所有 Conv+BN 折叠为
    Conv(bias=True)，推理图不含 BN，便于 NPU 编译；
  * 全部算子为标准 Conv（含 depthwise group conv）/BN/ReLU/Add。
"""
import logging

import torch
import torch.nn as nn

from ..builder import BACKBONES

logger = logging.getLogger('mmcv')


class _ConvBN(nn.Module):
    """Conv2d + BN (+ optional ReLU)，命名与 timm ConvNormAct 对齐。"""

    def __init__(self,
                 in_ch,
                 out_ch,
                 kernel_size=3,
                 stride=1,
                 groups=1,
                 act=True):
        super(_ConvBN, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _EdgeResidual(nn.Module):
    """Fused Inverted Bottleneck（MobileNetV4 EdgeResidual / FusedIB）。"""

    def __init__(self,
                 in_ch,
                 out_ch,
                 exp_kernel=3,
                 stride=1,
                 exp_ratio=4.0):
        super(_EdgeResidual, self).__init__()
        mid_ch = int(round(in_ch * exp_ratio))
        self.conv_exp = nn.Conv2d(
            in_ch,
            mid_ch,
            exp_kernel,
            stride=stride,
            padding=exp_kernel // 2,
            bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.act1 = nn.ReLU(inplace=False)
        self.conv_pwl = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv_exp(x)))
        x = self.bn2(self.conv_pwl(x))
        return x


class _UIR(nn.Module):
    """Universal Inverted Residual（MobileNetV4 UIB/ExtraDW/ConvNeXt/FFN 统一块）。"""

    def __init__(self,
                 in_ch,
                 out_ch,
                 dw_start_k=3,
                 dw_mid_k=3,
                 stride=1,
                 exp_ratio=4.0):
        super(_UIR, self).__init__()
        mid_ch = int(round(in_ch * exp_ratio))
        self.has_skip = (in_ch == out_ch and stride == 1)
        if dw_start_k > 0:
            # timm 约定：有 dw_mid 时 stride 放在 dw_mid 上，否则放在 dw_start 上
            start_stride = 1 if dw_mid_k > 0 else stride
            self.dw_start = _ConvBN(
                in_ch,
                in_ch,
                dw_start_k,
                stride=start_stride,
                groups=in_ch,
                act=False)
        else:
            self.dw_start = nn.Identity()
        self.pw_exp = _ConvBN(in_ch, mid_ch, 1, stride=1, act=True)
        if dw_mid_k > 0:
            self.dw_mid = _ConvBN(
                mid_ch,
                mid_ch,
                dw_mid_k,
                stride=stride,
                groups=mid_ch,
                act=True)
        else:
            self.dw_mid = nn.Identity()
        self.pw_proj = _ConvBN(mid_ch, out_ch, 1, stride=1, act=False)

    def forward(self, x):
        shortcut = x
        x = self.dw_start(x)
        x = self.pw_exp(x)
        x = self.dw_mid(x)
        x = self.pw_proj(x)
        if self.has_skip:
            x = x + shortcut
        return x


class _ConvBnAct(nn.Module):
    """Conv + BN + ReLU（stage4 的 1x1 卷积 head）。"""

    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1):
        super(_ConvBnAct, self).__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(self.bn1(self.conv(x)))


@BACKBONES.register_module()
class MobileNetV4Medium(nn.Module):
    """MobileNetV4-Conv-Medium backbone，支持加载 timm ImageNet 预训练权重。"""

    def __init__(self,
                 pretrained=None,
                 out_stages=(2, 4),
                 **kwargs):
        super(MobileNetV4Medium, self).__init__()
        self.pretrained = pretrained
        self.out_stages = tuple(out_stages)

        self.conv_stem = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.ReLU(inplace=False)

        stage0 = nn.Sequential(
            _EdgeResidual(32, 48, exp_kernel=3, stride=2, exp_ratio=4.0))
        stage1 = nn.Sequential(
            _UIR(48, 80, dw_start_k=3, dw_mid_k=5, stride=2, exp_ratio=4.0),
            _UIR(80, 80, dw_start_k=3, dw_mid_k=3, stride=1, exp_ratio=2.0))
        stage2 = nn.Sequential(
            _UIR(80, 160, dw_start_k=3, dw_mid_k=5, stride=2, exp_ratio=6.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=3, stride=1, exp_ratio=4.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=3, stride=1, exp_ratio=4.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=5, stride=1, exp_ratio=4.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=3, stride=1, exp_ratio=4.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=0, stride=1, exp_ratio=4.0),
            _UIR(160, 160, dw_start_k=0, dw_mid_k=0, stride=1, exp_ratio=2.0),
            _UIR(160, 160, dw_start_k=3, dw_mid_k=0, stride=1, exp_ratio=4.0))
        stage3 = nn.Sequential(
            _UIR(160, 256, dw_start_k=5, dw_mid_k=5, stride=2, exp_ratio=6.0),
            _UIR(256, 256, dw_start_k=5, dw_mid_k=5, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=3, dw_mid_k=5, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=3, dw_mid_k=5, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=0, dw_mid_k=0, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=3, dw_mid_k=0, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=3, dw_mid_k=5, stride=1, exp_ratio=2.0),
            _UIR(256, 256, dw_start_k=5, dw_mid_k=5, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=0, dw_mid_k=0, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=0, dw_mid_k=0, stride=1, exp_ratio=4.0),
            _UIR(256, 256, dw_start_k=5, dw_mid_k=0, stride=1, exp_ratio=2.0))
        stage4 = nn.Sequential(_ConvBnAct(256, 960, kernel_size=1, stride=1))

        self.blocks = nn.Sequential(stage0, stage1, stage2, stage3, stage4)
        self._init_default_weights()

    def _init_default_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def init_weights(self):
        """若提供 pretrained（timm 权重文件路径），加载 MobileNetV4 权重。"""
        self._init_default_weights()
        if not self.pretrained:
            return
        ckpt = torch.load(self.pretrained, map_location='cpu')
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state = ckpt['state_dict']
        elif isinstance(ckpt, dict) and 'model' in ckpt:
            state = ckpt['model']
        else:
            state = ckpt
        # 去掉可能存在的 module. 前缀
        cleaned = {}
        for k, v in state.items():
            if k.startswith('module.'):
                k = k[len('module.'):]
            cleaned[k] = v
        model_state = self.state_dict()
        matched = {}
        missing_ours = []
        for k, v in model_state.items():
            if k in cleaned and tuple(cleaned[k].shape) == tuple(v.shape):
                matched[k] = cleaned[k]
            else:
                missing_ours.append(k)
        if missing_ours:
            raise RuntimeError(
                'MobileNetV4 pretrained 缺少/形状不匹配参数: %s'
                % (missing_ours[:10],))
        self.load_state_dict(matched, strict=True)
        logger.info('Loaded MobileNetV4 pretrained weights from %s '
                    '(%d tensors; ignored classifier keys)',
                    self.pretrained, len(matched))

    def forward(self, x):
        x = self.act1(self.bn1(self.conv_stem(x)))
        feats = []
        for idx, stage in enumerate(self.blocks):
            x = stage(x)
            if idx in self.out_stages:
                feats.append(x)
        return tuple(feats)

    # ------------------------------------------------------------------
    # 部署辅助：将 BN 折叠进卷积（推理图无 BN，精度等价 eval 模式）
    # ------------------------------------------------------------------
    def fuse_bn(self):
        """把所有 Conv+BN 折叠成带 bias 的 Conv2d，并删除 BN 层。"""
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        self.eval()

        def _fold(module, conv_attr, bn_attr):
            conv = getattr(module, conv_attr, None)
            bn = getattr(module, bn_attr, None)
            if conv is None or not isinstance(bn, nn.BatchNorm2d):
                return
            fused = fuse_conv_bn_eval(conv, bn)
            setattr(module, conv_attr, fused)
            setattr(module, bn_attr, nn.Identity())

        _fold(self, 'conv_stem', 'bn1')
        for m in self.modules():
            if isinstance(m, _ConvBN):
                _fold(m, 'conv', 'bn')
            elif isinstance(m, _EdgeResidual):
                _fold(m, 'conv_exp', 'bn1')
                _fold(m, 'conv_pwl', 'bn2')
            elif isinstance(m, _ConvBnAct):
                _fold(m, 'conv', 'bn1')
        return self
