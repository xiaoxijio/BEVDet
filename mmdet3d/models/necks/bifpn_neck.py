# Copyright (c) Phigent Robotics. All rights reserved.
"""无 BN、对编译友好的"残差式"两级 BiFPN 图像 neck（r2 配置使用）。

背景：
    EfficientNetB0HZ 输出两个尺度：
        P4: (B, 112, 16, 44)
        P5: (B, 1280, 8, 22)
    原始 ``CustomFPN`` 只做：两个 1x1 lateral -> P5 上采样与 P4 相加 -> 一个
    3x3 fpn conv，输出 P4 (B, 256, 16, 44)。

本模块保留原始 CustomFPN 的完整路径作为主干（权重与 r1 的
``img_neck.lateral_convs.*`` / ``img_neck.fpn_convs.0.conv.*`` 同名，可直接
加载 r1 训练好的权重），并额外加一个 BiFPN 风格的双向加权融合分支作为
**零初始化残差**：
    base   = fpn_conv(P4 + Up(P5))                 # 与 r1 CustomFPN 完全一致
    P4_td  = Conv3x3(fuse(P4,     Up(P5)))         # BiFPN top-down 节点
    P5_out = Conv3x3(fuse(P5,     Down(P4_td)))    # BiFPN bottom-up 节点
    P4_out = Conv3x3(fuse(P4,     Up(P5_out)))     # BiFPN top-down 输出
    out    = base + out_proj(P4_out)               # out_proj 零初始化
（以上 3 个节点可重复 ``num_repeats`` 次，每次接续上一轮的 P4/P5。）

其中 fuse 为 fast normalized fusion：
    w = ReLU(w_raw); w = w / (sum(w) + 1e-4); out = sum_i w_i * x_i
w_raw 为每个输入一个可学习标量参数（每个节点 2 个）。

为什么这样设计（重要）：
  * 若直接把 r1 的 3x3 fpn conv 权重复制到多个串行 BiFPN 节点里，原权重是
    为"单次卷积"训练的，反复复合会放大激活（实测 r2 第一版 neck 特征 std
    从 3.2 变成 65、约 53% 被 ReLU 截成 0、heatmap logits 达 ±2000），导致
    5 epoch 微调完全无法收敛；
  * 现在主路径与 r1 完全一致，BiFPN 分支输出经零初始化的 1x1 out_proj 加到
    主路径上，初始 forward 与 r1 逐位一致；训练时先从 out_proj 开始学习，
    随后 BiFPN 节点获得梯度并学习多尺度双向融合残差，适合 r1 warm-start。
  * 全程无 BN（Conv + bias），节点激活用 ReLU；上采样 bilinear
    align_corners=False，下采样 MaxPool2d；全部标准算子（Conv/ReLU/Add/
    Mul/Resize/MaxPool），对 NPU 编译/量化友好。
  * 输出仍是 P4 单尺度 (B, out_channels, 16, 44)，下游 view transformer 不变。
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
            num_repeats (int): BiFPN 分支重复次数，每次含 3 个节点。
            upsample_cfg (dict): 上采样配置（默认 bilinear, align_corners=False）。
            norm_cfg (dict|None): 归一化层配置，None 表示无 BN。
            act_cfg (dict|None): BiFPN 节点卷积后的激活配置（默认 ReLU）。
            init_cfg: 保留参数以兼容配置继承。
            **kwargs: 忽略从 CustomFPN 继承下来的无效字段（num_outs 等）。
        """
        super(BiFPNNeck, self).__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_repeats = num_repeats
        self.upsample_cfg = upsample_cfg.copy()
        self.fp16_enabled = False

        # 1x1 lateral 投影：命名与 CustomFPN 一致，直接复用 r1 预训练权重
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
        # 原始 CustomFPN 主路径的 3x3 fpn conv：命名与 r1 一致，直接加载权重
        # 注意 r1 的 CustomFPN 此处 act_cfg=None（没有 ReLU），保持一致
        self.fpn_convs = nn.ModuleList([
            ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=None,
                inplace=False),
        ])

        # BiFPN 双向融合分支的节点卷积（每次 repeat 3 个节点）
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
        # 残差输出投影：1x1 Conv，零初始化，保证初始输出 == 原始 CustomFPN
        self.out_proj = nn.Conv2d(
            out_channels, out_channels, kernel_size=1, padding=0, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def init_weights(self):
        """初始化后确保残差投影保持零初始化（其余卷积保持默认初始化）。"""
        super(BiFPNNeck, self).init_weights()
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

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

        # 1) 原始 CustomFPN 主路径（与 r1 完全一致）
        p4 = self.lateral_convs[0](inputs[0])
        p5 = self.lateral_convs[1](inputs[1])
        p5_up = F.interpolate(p5, size=p4.shape[2:], **self.upsample_cfg)
        base = self.fpn_convs[0](p4 + p5_up)

        # 2) BiFPN 风格双向加权融合分支（仅输出残差，初始为 0）
        q4, q5 = p4, p5
        for r in range(self.num_repeats):
            node_base = 3 * r
            # top-down：P5 上采样到 P4 后与 P4 加权融合
            q5_up = F.interpolate(q5, size=q4.shape[2:], **self.upsample_cfg)
            q4_td = self.node_convs[node_base](
                self._fuse(node_base, [q4, q5_up]))
            # bottom-up：P4_td 2 倍下采样后与 P5 加权融合
            q4_down = F.max_pool2d(q4_td, kernel_size=2, stride=2)
            q5_out = self.node_convs[node_base + 1](
                self._fuse(node_base + 1, [q5, q4_down]))
            # 再 top-down 得到融合后的 P4
            q5_out_up = F.interpolate(
                q5_out, size=q4.shape[2:], **self.upsample_cfg)
            q4_out = self.node_convs[node_base + 2](
                self._fuse(node_base + 2, [q4, q5_out_up]))
            q4, q5 = q4_out, q5_out

        # 3) 残差相加：out_proj 零初始化，初始输出 == base == r1 CustomFPN
        return base + self.out_proj(q4)
