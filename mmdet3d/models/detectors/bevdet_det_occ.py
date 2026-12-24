# Copyright (c) Phigent Robotics. All rights reserved.
"""单帧检测 + 占用预测联合检测器。

在 BEVDet 的 CenterHead（``pts_bbox_head``）和 FlashOCC 的 ``occ_head``
之间共享同一个图像 backbone / neck / LSS view transformer / BEV encoder，
结构对应 ``bevdet-efficientnetHz-cbgs-relu6.onnx`` 与 ``flashocc_opt.onnx``
两个 ONNX 合并后的网络。
"""
import torch
import torch.nn.functional as F

from mmdet.models import DETECTORS
from .. import builder
from .bevdet import BEVDet


@DETECTORS.register_module()
class BEVDetDetOcc(BEVDet):

    def __init__(self,
                 occ_head=None,
                 occ_loss_weight=1.0,
                 det_adapter=None,
                 occ_adapter=None,
                 depth_loss_weight=0.0,
                 occ_bev_crop_size=0,
                 occ_bev_resize_size=0,
                 freeze_occ_head=False,
                 **kwargs):
        """
        参数：
            occ_head (dict|None): 占用头配置（BEVOCCHead2D）。
            occ_loss_weight (float): 占用 loss 权重。
            det_adapter (dict|None): 检测分支的轻量残差 adapter 配置
                （TaskResidualAdapter，r3 使用）；为 None 时不加。
            occ_adapter (dict|None): 占用分支的轻量残差 adapter 配置
                （TaskResidualAdapter，r3 使用）；为 None 时不加。
            depth_loss_weight (float): LiDAR 深度监督 loss 权重（r7 使用）；
                0 表示不启用深度监督（r1-r6 默认行为）。
            occ_bev_crop_size (int): 占用分支输入的中心裁剪尺寸（全范围共享
                BEV 为 128x128@±51.2m，occ 取中心 64x64 即 ±25.6m）；0 表示
                不裁剪（旧 ±25.6m 配置）。
            occ_bev_resize_size (int): 裁剪后双线性上采样到的边长（默认 128，
                对应 occ 头与 128x128@0.4m 的 occ GT）；0 表示不缩放。
            freeze_occ_head (bool): 是否冻结 occ_head 参数（requires_grad=False）。
                ep2 阶段一 det-only 训练时设为 True：保留 occ 头权重（便于阶段二
                直接加载），但不参与梯度和 DDP 同步；若 occ_loss_weight<=0
                forward_train 也不会计算 occ 分支前向/loss。
        """
        super(BEVDetDetOcc, self).__init__(**kwargs)
        self.occ_head = builder.build_head(occ_head) \
            if occ_head is not None else None
        self.occ_loss_weight = occ_loss_weight
        self.det_adapter = builder.build_neck(det_adapter) \
            if det_adapter is not None else None
        self.occ_adapter = builder.build_neck(occ_adapter) \
            if occ_adapter is not None else None
        self.depth_loss_weight = depth_loss_weight
        self.occ_bev_crop_size = occ_bev_crop_size
        self.occ_bev_resize_size = occ_bev_resize_size
        self.freeze_occ_head = freeze_occ_head
        if self.occ_head is not None and self.freeze_occ_head:
            for p in self.occ_head.parameters():
                p.requires_grad_(False)

    def _det_feats(self, img_feats):
        """检测分支输入：可选先经过 det 残差 adapter。"""
        if self.det_adapter is None:
            return img_feats
        return [self.det_adapter(feat) for feat in img_feats]

    def _occ_feat(self, img_feats):
        """占用分支输入：中心裁剪到 ±25.6m、上采样回 occ 头分辨率，再过 adapter。"""
        bev_feat = img_feats[0]
        crop_size = int(self.occ_bev_crop_size or 0)
        if crop_size > 0:
            h, w = bev_feat.shape[-2:]
            if h != crop_size or w != crop_size:
                top = (h - crop_size) // 2
                left = (w - crop_size) // 2
                bev_feat = bev_feat[:, :, top:top + crop_size,
                                    left:left + crop_size]
        resize_size = int(self.occ_bev_resize_size or 0)
        if resize_size > 0 and tuple(bev_feat.shape[-2:]) != (
                resize_size, resize_size):
            # 标准 bilinear 上采样（align_corners=False 与 ONNX Resize 对齐）
            bev_feat = F.interpolate(
                bev_feat,
                size=(resize_size, resize_size),
                mode='bilinear',
                align_corners=False)
        if self.occ_adapter is not None:
            bev_feat = self.occ_adapter(bev_feat)
        return bev_feat

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        img_feats, pts_feats, depth = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        losses = dict()
        # 检测分支（BEVDet CenterHead）：可选先过 det 残差 adapter
        losses_pts = self.forward_pts_train(
            self._det_feats(img_feats), gt_bboxes_3d, gt_labels_3d,
            img_metas, gt_bboxes_ignore)
        losses.update(losses_pts)
        # 占用分支（FlashOCC BEVOCCHead2D）：共享 BEV 特征，可选过 occ adapter
        # occ_loss_weight<=0（ep2 阶段一 det-only）时完全跳过 occ 前向/loss，
        # 保证不会因未使用 occ_head 参数触发 DDP 报错，也省掉 occ 头计算。
        if self.occ_head is not None and self.occ_loss_weight > 0:
            occ_pred = self.occ_head(self._occ_feat(img_feats))
            loss_occ = self.occ_head.loss(
                occ_pred, kwargs['voxel_semantics'], kwargs['mask_camera'])
            if self.occ_loss_weight != 1.0:
                loss_occ = {
                    k: v * self.occ_loss_weight
                    for k, v in loss_occ.items()
                }
            losses.update(loss_occ)
        # 可选 LiDAR 深度监督（仅训练阶段计算 loss，不改变推理/导出结构）
        if self.depth_loss_weight > 0 and kwargs.get('gt_depth') is not None:
            loss_depth = self.img_view_transformer.get_depth_loss(
                kwargs['gt_depth'], depth)
            losses['loss_depth'] = loss_depth * self.depth_loss_weight
        return losses

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        img_feats, _, _ = self.extract_feat(
            points, img=img, img_metas=img_metas, **kwargs)
        bbox_list = [dict() for _ in range(len(img_metas))]
        bbox_pts = self.simple_test_pts(
            self._det_feats(img_feats), img_metas, rescale=rescale)
        occ_list = None
        if self.occ_head is not None:
            occ_pred = self.occ_head(self._occ_feat(img_feats))
            occ_list = self.occ_head.get_occ(occ_pred, img_metas)
        for i, (result_dict, pts_bbox) in enumerate(zip(bbox_list, bbox_pts)):
            result_dict['pts_bbox'] = pts_bbox
            if occ_list is not None:
                result_dict['occ'] = occ_list[i]
        return bbox_list

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        img_feats, _, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        outs = self.pts_bbox_head(self._det_feats(img_feats))
        if self.occ_head is not None:
            occ_outs = self.occ_head(self._occ_feat(img_feats))
            return outs, occ_outs
        return outs
