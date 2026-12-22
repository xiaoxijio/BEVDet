# Copyright (c) Phigent Robotics. All rights reserved.
"""无 BN、对编译友好的两级 BiFPN 图像 neck（r2 配置使用）。

EfficientNetB0HZ 输出两个尺度：
    P4: (B, 112, 16, 44)
    P5: (B, 1280, 8, 22)

原始 ``CustomFPN`` 只做：两个 1x1 lateral -> P5 上采样与 P4 相加 -> 一个
3x3 fpn conv，输出 P4 (B, 256, 16, 44)。本模块改成 BiFPN 风格的双向
加权融合（top-down + bottom-up），每个 repeat 包含 3 个节点：
    P4_td  = Conv3x3(fuse(P4,       Up(P5)))
    P5_out = Conv3x3(fuse(P5,       Down(P4_td)))
    P4_out = Conv3x3(fuse(P4,       Up(P5_out)))
其中 fuse 为 fast normalized fusion：
    w = ReLU(w_raw); w = w / (sum(w) + 1e-4); out = sum_i w_i * x_i
w_raw 为每个输入一个可学习标量参数（总共 2 个/节点）。

为与编译部署对齐：
  * 全程无 BN（Conv + bias），节点激活用 ReLU；
  * 上采样用 bilinear + align_corners=False（与 ONNX 的 pytorch_half_pixel
    一致），下采样用标准 MaxPool2d；
  * 全部为标准算子（Conv/ReLU/Add/Mul/Resize/MaxPool），不依赖自定义算子；
  * ``lateral_convs`` 与原始 CustomFPN 同名同结构，可直接加载其预训练权重；
  * 输出仍是 P4 单尺度 (B, out_channels, 16, 44)，下游 view transformer
    无需任何修改。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule, auto_fp16

from ..builder import NECKS


@NECKS.register_module()
class BiFPNNeck(BaseModule):

    def __init__(self,
                 in_channels=[112, 1280],
                 out_channels=256,
                 num_repeats=2,
                 upsample_cfg=dict(mode='bilinear', align_corners=False),
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None,
                 **kwargs):
        """
        参数：
            in_channels (list[int]): 输入两个尺度的通道数 [P4, P5]。
            out_channels (int): 各节点输出通道数。
            num_repeats (int): BiFPN 重复次数，每次含 top-down/bottom-up 节点。
            upsample_cfg (dict): 上采样配置（默认 bilinear, align_corners=False）。
            norm_cfg (dict|None): 归一化层配置，None 表示无 BN。
            act_cfg (dict|None): 节点卷积后的激活配置（默认 ReLU）。
            init_cfg: 保留参数以兼容配置继承，本模块内部不依赖 init_cfg。
            **kwargs: 忽略从 CustomFPN 继承下来的无效字段（num_outs 等）。
        """
        super(BiFPNNeck, self).__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_repeats = num_repeats
        self.upsample_cfg = upsample_cfg.copy()
        self.fp16_enabled = False

        # 1x1 lateral 投影：命名与 CustomFPN 一致，便于加载原预训练权重
        self.lateral_convs = nn.ModuleList([
            ConvModule(
                in_channels[0],
                out_channels,
                1,
                norm_cfg=norm_cfg,
                act_cfg=None,
                inplace=False),
            ConvModule(
                in_channels[1],
                out_channels,
                1,
                norm_cfg=norm_cfg,
                act_cfg=None,
                inplace=False),
        ])
        # 每个 repeat 3 个节点卷积：P4_td / P5_out / P4_out
        self.node_convs = nn.ModuleList([
            ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False) for _ in range(3 * num_repeats)
        ])
        # fast normalized fusion 的可学习权重组，每组 2 个输入权重
        self.fusion_weights = nn.ParameterList([
            nn.Parameter(torch.ones(2)) for _ in range(3 * num_repeats)
        ])

    def _fuse(self, idx, feats):
        """fast normalized fusion：ReLU 后归一化，使权重和约为 1。"""
        w = F.relu(self.fusion_weights[idx])
        w = w / (w.sum() + 1e-4)
        out = w[0] * feats[0]
        for i in range(1, len(feats)):
            out = out + w[i] * feats[i]
        return out

    @auto_fp16()
    def forward(self, inputs):
        assert len(inputs) == 2, \
            f'BiFPNNeck 需要 2 个输入尺度，实际 {len(inputs)} 个'
        p4 = self.lateral_convs[0](inputs[0])
        p5 = self.lateral_convs[1](inputs[1])
        for r in range(self.num_repeats):
            base = 3 * r
            # top-down：P5 上采样到 P4 后与 P4 加权融合
            p5_up = F.interpolate(
                p5, size=p4.shape[2:], **self.upsample_cfg)
            p4_td = self.node_convs[base](self._fuse(base, [p4, p5_up]))
            # bottom-up：P4_td 2 倍下采样后与 P5 加权融合
            p4_down = F.max_pool2d(p4_td, kernel_size=2, stride=2)
            p5_out = self.node_convs[base + 1](
                self._fuse(base + 1, [p5, p4_down]))
            # 再 top-down 得到融合后的 P4 输出
            p5_out_up = F.interpolate(
                p5_out, size=p4.shape[2:], **self.upsample_cfg)
            p4_out = self.node_convs[base + 2](
                self._fuse(base + 2, [p4, p5_out_up]))
            p4, p5 = p4_out, p5_out
        return p4
