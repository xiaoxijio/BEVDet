# Copyright (c) OpenMMLab. All rights reserved.
"""FlashOCC 2D 占用预测头（无 BN），与 ``flashocc_opt.onnx`` 对齐。

predicter 用两个 1×1 卷积作用在 NCHW 特征上实现：
数学上等价于原 FlashOCC 在 NHWC 上做的
``Linear(out_dim, out_dim) -> Softplus -> Linear(out_dim, Dz*num_classes)``，
但全程保持 NCHW，去掉了 Transpose / MatMul 组合，对编译更友好。
"""
import numpy as np
import torch
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule
from torch import nn

from ..builder import HEADS, build_loss


# nuScenes 18 个占用类别的样本频率（class_balance 时使用）
nusc_class_frequencies = np.array([
    944004, 1897170, 152386, 2391677, 16957802, 724139, 189027, 2074468,
    413451, 2384460, 5916653, 175883646, 4275424, 51393615, 61411620,
    105975596, 116424404, 1892500630
])


@HEADS.register_module()
class BEVOCCHead2D(BaseModule):

    def __init__(self,
                 in_dim=128,
                 out_dim=128,
                 Dz=16,
                 use_mask=True,
                 num_classes=18,
                 use_predicter=True,
                 class_balance=False,
                 loss_occ=None):
        super(BEVOCCHead2D, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.Dz = Dz
        out_channels = out_dim if use_predicter else num_classes * Dz
        self.final_conv = ConvModule(
            in_dim,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            conv_cfg=dict(type='Conv2d'),
            norm_cfg=None,
            act_cfg=dict(type='ReLU'))
        self.use_predicter = use_predicter
        if use_predicter:
            # 与 ONNX 图中两个 Linear 层等价的 1x1 卷积
            self.predicter = nn.Sequential(
                nn.Conv2d(self.out_dim, self.out_dim, kernel_size=1,
                          padding=0, bias=True),
                nn.Softplus(),
                nn.Conv2d(self.out_dim, num_classes * Dz, kernel_size=1,
                          padding=0, bias=True),
            )

        self.use_mask = use_mask
        self.num_classes = num_classes
        self.class_balance = class_balance
        if self.class_balance:
            class_weights = torch.from_numpy(
                1 / np.log(nusc_class_frequencies[:num_classes] + 0.001))
            self.cls_weights = class_weights
            loss_occ['class_weight'] = class_weights
        self.loss_occ = build_loss(loss_occ)

    def forward(self, img_feats):
        """参数：
            img_feats: (B, C, H, W) BEV 特征。

        返回：
            Tensor: (B, Dx=W, Dy=H, Dz, num_classes) logits，
            布局与 FlashOCC 的 ``BEVOCCHead2D`` 一致。
        """
        logits = self.final_conv(img_feats)    # (B, out_dim / C*Dz, H, W)
        B, _, H, W = logits.shape
        if self.use_predicter:
            logits = self.predicter(logits)    # (B, Dz * n_cls, H, W)
            logits = logits.view(B, self.Dz, self.num_classes, H, W)
            # (B, Dz, n_cls, H, W) -> (B, W, H, Dz, n_cls)
            occ_pred = logits.permute(0, 4, 3, 1, 2).contiguous()
        else:
            logits = logits.view(B, self.Dz, self.num_classes, H, W)
            occ_pred = logits.permute(0, 4, 3, 1, 2).contiguous()
        return occ_pred

    def forward_nchw(self, img_feats):
        """返回 NCHW 形式的 logits (B, Dz*num_classes, H, W)，供导出使用。"""
        logits = self.final_conv(img_feats)
        if self.use_predicter:
            logits = self.predicter(logits)
        return logits

    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """参数：
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()
        if self.use_mask:
            mask_camera = mask_camera.to(torch.int32)
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)
            mask_camera = mask_camera.reshape(-1)
            if self.class_balance:
                valid_voxels = voxel_semantics[mask_camera.bool()]
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (
                        valid_voxels == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = mask_camera.sum()
            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                mask_camera,
                avg_factor=num_total_samples)
            loss['loss_occ'] = loss_occ
        else:
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)
            if self.class_balance:
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (
                        voxel_semantics == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = len(voxel_semantics)
            loss_occ = self.loss_occ(
                preds, voxel_semantics, avg_factor=num_total_samples)
            loss['loss_occ'] = loss_occ
        return loss

    def get_occ(self, occ_pred, img_metas=None):
        occ_score = occ_pred.softmax(-1)
        occ_res = occ_score.argmax(-1)
        occ_res = occ_res.cpu().numpy().astype(np.uint8)
        return list(occ_res)
