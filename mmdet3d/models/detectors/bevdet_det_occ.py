# Copyright (c) Phigent Robotics. All rights reserved.
"""单帧检测 + 占用预测联合检测器。

在 BEVDet 的 CenterHead（``pts_bbox_head``）和 FlashOCC 的 ``occ_head``
之间共享同一个图像 backbone / neck / LSS view transformer / BEV encoder，
结构对应 ``bevdet-efficientnetHz-cbgs-relu6.onnx`` 与 ``flashocc_opt.onnx``
两个 ONNX 合并后的网络。
"""
import torch

from mmdet.models import DETECTORS
from .. import builder
from .bevdet import BEVDet


@DETECTORS.register_module()
class BEVDetDetOcc(BEVDet):

    def __init__(self, occ_head=None, occ_loss_weight=1.0, **kwargs):
        super(BEVDetDetOcc, self).__init__(**kwargs)
        self.occ_head = builder.build_head(occ_head) \
            if occ_head is not None else None
        self.occ_loss_weight = occ_loss_weight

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
        img_feats, pts_feats, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        losses = dict()
        # 检测分支（BEVDet CenterHead）
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        # 占用分支（FlashOCC BEVOCCHead2D），复用共享的 BEV 特征
        if self.occ_head is not None:
            occ_pred = self.occ_head(img_feats[0])
            loss_occ = self.occ_head.loss(
                occ_pred, kwargs['voxel_semantics'], kwargs['mask_camera'])
            if self.occ_loss_weight != 1.0:
                loss_occ = {
                    k: v * self.occ_loss_weight
                    for k, v in loss_occ.items()
                }
            losses.update(loss_occ)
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
        bbox_pts = self.simple_test_pts(img_feats, img_metas, rescale=rescale)
        occ_list = None
        if self.occ_head is not None:
            occ_pred = self.occ_head(img_feats[0])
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
        outs = self.pts_bbox_head(img_feats)
        if self.occ_head is not None:
            occ_outs = self.occ_head(img_feats[0])
            return outs, occ_outs
        return outs
