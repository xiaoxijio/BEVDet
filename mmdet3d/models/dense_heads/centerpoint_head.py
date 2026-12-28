# Copyright (c) OpenMMLab. All rights reserved.
import copy

import numpy as np
import torch
from mmcv.cnn import ConvModule, build_conv_layer
from mmcv.ops import diff_iou_rotated_3d
from mmcv.runner import BaseModule
from torch import nn

from mmdet3d.core import (circle_nms, draw_heatmap_gaussian, gaussian_radius,
                          xywhr2xyxyr)
from mmdet3d.core.post_processing import nms_bev
from mmdet3d.models import builder
from mmdet3d.models.utils import clip_sigmoid
from mmdet.core import build_bbox_coder, multi_apply, reduce_mean
from ..builder import HEADS, build_loss


_GAUSSIAN_KERNEL_CACHE = {}


def _get_gaussian_kernel(diameter):
    """按直径缓存 numpy 高斯核（训练目标生成在 CPU 上，避免逐框分配/拷贝）。"""
    kernel = _GAUSSIAN_KERNEL_CACHE.get(diameter)
    if kernel is None:
        from mmdet3d.core.utils.gaussian import gaussian_2d
        kernel = gaussian_2d((diameter, diameter),
                             sigma=diameter / 6).astype(np.float32)
        _GAUSSIAN_KERNEL_CACHE[diameter] = kernel
    return kernel


class _DSConvBlock(nn.Module):
    """轻量 depthwise-separable 3x3 卷积块（无 BN，标准算子，适合 NPU）。"""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        super(_DSConvBlock, self).__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=in_ch,
            bias=True)
        self.act1 = nn.ReLU(inplace=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.act2 = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.act1(self.dw(x))
        x = self.act2(self.pw(x))
        return x


class _DSResidualBlock(nn.Module):
    """depthwise 3x3 + pointwise 1x1 残差块（无 BN）。"""

    def __init__(self, channels, kernel_size=3):
        super(_DSResidualBlock, self).__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=channels,
            bias=True)
        self.act = nn.ReLU(inplace=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x):
        return x + self.pw(self.act(self.dw(x)))


@HEADS.register_module()
class SeparateHead(BaseModule):
    """SeparateHead for CenterHead.

    Args:
        in_channels (int): Input channels for conv_layer.
        heads (dict): Conv information.
        head_conv (int, optional): Output channels.
            Default: 64.
        final_kernel (int, optional): Kernel size for the last conv layer.
            Default: 1.
        init_bias (float, optional): Initial bias. Default: -2.19.
        conv_cfg (dict, optional): Config of conv layer.
            Default: dict(type='Conv2d')
        norm_cfg (dict, optional): Config of norm layer.
            Default: dict(type='BN2d').
        bias (str, optional): Type of bias. Default: 'auto'.
    """

    def __init__(self,
                 in_channels,
                 heads,
                 head_conv=64,
                 final_kernel=1,
                 init_bias=-2.19,
                 conv_cfg=dict(type='Conv2d'),
                 norm_cfg=dict(type='BN2d'),
                 bias='auto',
                 init_cfg=None,
                 use_dw_sep=False,
                 **kwargs):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
            'behavior, init_cfg is not allowed to be set'
        super(SeparateHead, self).__init__(init_cfg=init_cfg)
        self.heads = heads
        self.init_bias = init_bias
        for head in self.heads:
            classes, num_conv = self.heads[head]

            conv_layers = []
            c_in = in_channels
            if use_dw_sep:
                # 轻量 depthwise-separable 分支：显存/计算量约为 3x3 Conv 的 1/8，
                # 最后一层用 1x1 卷积输出；保持无 BN/标准算子
                for i in range(num_conv - 1):
                    conv_layers.append(
                        _DSConvBlock(c_in, head_conv, kernel_size=final_kernel))
                    c_in = head_conv
                final_in = c_in if num_conv <= 1 else head_conv
                conv_layers.append(
                    nn.Conv2d(final_in, classes, 1, stride=1, padding=0,
                              bias=True))
            else:
                for i in range(num_conv - 1):
                    conv_layers.append(
                        ConvModule(
                            c_in,
                            head_conv,
                            kernel_size=final_kernel,
                            stride=1,
                            padding=final_kernel // 2,
                            bias=bias,
                            conv_cfg=conv_cfg,
                            norm_cfg=norm_cfg))
                    c_in = head_conv

                conv_layers.append(
                    build_conv_layer(
                        conv_cfg,
                        head_conv,
                        classes,
                        kernel_size=final_kernel,
                        stride=1,
                        padding=final_kernel // 2,
                        bias=True))
            conv_layers = nn.Sequential(*conv_layers)

            self.__setattr__(head, conv_layers)
            if head == 'heatmap':
                # 构造时即设置 heatmap 初始 bias，保证自定义 head 未走 init_weights
                # 也能从低前景概率稳定开始训练
                conv_layers[-1].bias.data.fill_(init_bias)

            if init_cfg is None:
                self.init_cfg = dict(type='Kaiming', layer='Conv2d')

    def init_weights(self):
        """Initialize weights."""
        super().init_weights()
        for head in self.heads:
            if head == 'heatmap':
                self.__getattr__(head)[-1].bias.data.fill_(self.init_bias)

    def forward(self, x):
        """Forward function for SepHead.

        Args:
            x (torch.Tensor): Input feature map with the shape of
                [B, 512, 128, 128].

        Returns:
            dict[str: torch.Tensor]: contains the following keys:

                -reg （torch.Tensor): 2D regression value with the
                    shape of [B, 2, H, W].
                -height (torch.Tensor): Height value with the
                    shape of [B, 1, H, W].
                -dim (torch.Tensor): Size value with the shape
                    of [B, 3, H, W].
                -rot (torch.Tensor): Rotation value with the
                    shape of [B, 2, H, W].
                -vel (torch.Tensor): Velocity value with the
                    shape of [B, 2, H, W].
                -heatmap (torch.Tensor): Heatmap with the shape of
                    [B, N, H, W].
        """
        ret_dict = dict()
        for head in self.heads:
            ret_dict[head] = self.__getattr__(head)(x)

        return ret_dict


@HEADS.register_module()
class DCNSeparateHead(BaseModule):
    r"""DCNSeparateHead for CenterHead.

    .. code-block:: none
            /-----> DCN for heatmap task -----> heatmap task.
    feature
            \-----> DCN for regression tasks -----> regression tasks

    Args:
        in_channels (int): Input channels for conv_layer.
        num_cls (int): Number of classes.
        heads (dict): Conv information.
        dcn_config (dict): Config of dcn layer.
        head_conv (int, optional): Output channels.
            Default: 64.
        final_kernel (int, optional): Kernel size for the last conv
            layer. Default: 1.
        init_bias (float, optional): Initial bias. Default: -2.19.
        conv_cfg (dict, optional): Config of conv layer.
            Default: dict(type='Conv2d')
        norm_cfg (dict, optional): Config of norm layer.
            Default: dict(type='BN2d').
        bias (str, optional): Type of bias. Default: 'auto'.
    """  # noqa: W605

    def __init__(self,
                 in_channels,
                 num_cls,
                 heads,
                 dcn_config,
                 head_conv=64,
                 final_kernel=1,
                 init_bias=-2.19,
                 conv_cfg=dict(type='Conv2d'),
                 norm_cfg=dict(type='BN2d'),
                 bias='auto',
                 init_cfg=None,
                 **kwargs):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
            'behavior, init_cfg is not allowed to be set'
        super(DCNSeparateHead, self).__init__(init_cfg=init_cfg)
        if 'heatmap' in heads:
            heads.pop('heatmap')
        # feature adaptation with dcn
        # use separate features for classification / regression
        self.feature_adapt_cls = build_conv_layer(dcn_config)

        self.feature_adapt_reg = build_conv_layer(dcn_config)

        # heatmap prediction head
        cls_head = [
            ConvModule(
                in_channels,
                head_conv,
                kernel_size=3,
                padding=1,
                conv_cfg=conv_cfg,
                bias=bias,
                norm_cfg=norm_cfg),
            build_conv_layer(
                conv_cfg,
                head_conv,
                num_cls,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=bias)
        ]
        self.cls_head = nn.Sequential(*cls_head)
        self.init_bias = init_bias
        # other regression target
        self.task_head = SeparateHead(
            in_channels,
            heads,
            head_conv=head_conv,
            final_kernel=final_kernel,
            bias=bias)
        if init_cfg is None:
            self.init_cfg = dict(type='Kaiming', layer='Conv2d')

    def init_weights(self):
        """Initialize weights."""
        super().init_weights()
        self.cls_head[-1].bias.data.fill_(self.init_bias)

    def forward(self, x):
        """Forward function for DCNSepHead.

        Args:
            x (torch.Tensor): Input feature map with the shape of
                [B, 512, 128, 128].

        Returns:
            dict[str: torch.Tensor]: contains the following keys:

                -reg （torch.Tensor): 2D regression value with the
                    shape of [B, 2, H, W].
                -height (torch.Tensor): Height value with the
                    shape of [B, 1, H, W].
                -dim (torch.Tensor): Size value with the shape
                    of [B, 3, H, W].
                -rot (torch.Tensor): Rotation value with the
                    shape of [B, 2, H, W].
                -vel (torch.Tensor): Velocity value with the
                    shape of [B, 2, H, W].
                -heatmap (torch.Tensor): Heatmap with the shape of
                    [B, N, H, W].
        """
        center_feat = self.feature_adapt_cls(x)
        reg_feat = self.feature_adapt_reg(x)

        cls_score = self.cls_head(center_feat)
        ret = self.task_head(reg_feat)
        ret['heatmap'] = cls_score

        return ret


@HEADS.register_module()
class CenterHead(BaseModule):
    """CenterHead for CenterPoint.

    Args:
        in_channels (list[int] | int, optional): Channels of the input
            feature map. Default: [128].
        tasks (list[dict], optional): Task information including class number
            and class names. Default: None.
        train_cfg (dict, optional): Train-time configs. Default: None.
        test_cfg (dict, optional): Test-time configs. Default: None.
        bbox_coder (dict, optional): Bbox coder configs. Default: None.
        common_heads (dict, optional): Conv information for common heads.
            Default: dict().
        loss_cls (dict, optional): Config of classification loss function.
            Default: dict(type='GaussianFocalLoss', reduction='mean').
        loss_bbox (dict, optional): Config of regression loss function.
            Default: dict(type='L1Loss', reduction='none').
        separate_head (dict, optional): Config of separate head. Default: dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3)
        share_conv_channel (int, optional): Output channels for share_conv
            layer. Default: 64.
        num_heatmap_convs (int, optional): Number of conv layers for heatmap
            conv layer. Default: 2.
        conv_cfg (dict, optional): Config of conv layer.
            Default: dict(type='Conv2d')
        norm_cfg (dict, optional): Config of norm layer.
            Default: dict(type='BN2d').
        bias (str, optional): Type of bias. Default: 'auto'.
    """

    def __init__(self,
                 in_channels=[128],
                 tasks=None,
                 train_cfg=None,
                 test_cfg=None,
                 bbox_coder=None,
                 common_heads=dict(),
                 loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
                 loss_bbox=dict(
                     type='L1Loss', reduction='none', loss_weight=0.25),
                 separate_head=dict(
                     type='SeparateHead', init_bias=-2.19, final_kernel=3),
                 share_conv_channel=64,
                 num_heatmap_convs=2,
                 conv_cfg=dict(type='Conv2d'),
                 norm_cfg=dict(type='BN2d'),
                 bias='auto',
                 norm_bbox=True,
                 init_cfg=None,
                 task_specific=True,
                 class_weight=None,
                 reg_class_weight=None,
                 iou_loss_weight=0.0,
                 iou_loss_type='giou'):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
            'behavior, init_cfg is not allowed to be set'
        super(CenterHead, self).__init__(init_cfg=init_cfg)

        num_classes = [len(t['class_names']) for t in tasks]
        self.class_names = [t['class_names'] for t in tasks]
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.norm_bbox = norm_bbox

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.bbox_coder = build_bbox_coder(bbox_coder)
        self.num_anchor_per_locs = [n for n in num_classes]
        self.fp16_enabled = False
        self.class_weight = class_weight
        # 可选：回归/L1 loss 按类别加权（与 class_weight 相互独立，默认 None
        # 保持原行为；用于缓解 construction/trailer/bicycle 等稀有类样本回归
        # 梯度被多数类淹没）。注意这里不做归一化，调用方可自行给相对权重。
        self.reg_class_weight = reg_class_weight
        # 可选：解码后 3D box 的 Rotated IoU / GIoU 回归 loss（训练专用，
        # 不改变推理图）；默认 0 关闭。
        self.iou_loss_weight = float(iou_loss_weight)
        self.iou_loss_type = str(iou_loss_type)
        if self.iou_loss_type not in ('iou', 'giou'):
            raise ValueError(
                'iou_loss_type must be "iou" or "giou", got %r' %
                (self.iou_loss_type,))
        use_dw_sep = bool(separate_head.get('use_dw_sep', False))

        # a shared convolution
        if use_dw_sep:
            # 1x1 降维 + depthwise-separable 残差块：保留空间感受野同时大幅降低
            # 128x128 BEV 特征上的 3x3 卷积计算量
            self.shared_conv = nn.Sequential(
                nn.Conv2d(in_channels, share_conv_channel, 1, bias=True),
                nn.ReLU(inplace=False),
                _DSResidualBlock(share_conv_channel, kernel_size=3))
        else:
            self.shared_conv = ConvModule(
                in_channels,
                share_conv_channel,
                kernel_size=3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                bias=bias)

        self.task_heads = nn.ModuleList()

        for num_cls in num_classes:
            heads = copy.deepcopy(common_heads)
            heads.update(dict(heatmap=(num_cls, num_heatmap_convs)))
            separate_head.update(
                in_channels=share_conv_channel, heads=heads, num_cls=num_cls)
            self.task_heads.append(builder.build_head(separate_head))

        self.with_velocity = 'vel' in common_heads.keys()
        self.task_specific = task_specific

    def forward_single(self, x):
        """Forward function for CenterPoint.

        Args:
            x (torch.Tensor): Input feature map with the shape of
                [B, 512, 128, 128].

        Returns:
            list[dict]: Output results for tasks.
        """
        ret_dicts = []

        x = self.shared_conv(x) # (B, 64, 128, 128)

        for task in self.task_heads:
            ret_dicts.append(task(x))

        return ret_dicts

    def forward(self, feats):
        """Forward pass.

        Args:
            feats (list[torch.Tensor]): Multi-level features, e.g.,
                features produced by FPN.

        Returns:
            tuple(list[dict]): Output results for tasks.
        """
        return multi_apply(self.forward_single, feats)

    def _gather_feat(self, feat, ind, mask=None):
        """Gather feature map.

        Given feature map and index, return indexed feature map.

        Args:
            feat (torch.tensor): Feature map with the shape of [B, H*W, 10].
            ind (torch.Tensor): Index of the ground truth boxes with the
                shape of [B, max_obj].
            mask (torch.Tensor, optional): Mask of the feature map with the
                shape of [B, max_obj]. Default: None.

        Returns:
            torch.Tensor: Feature map after gathering with the shape
                of [B, max_obj, 10].
        """
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def get_targets(self, gt_bboxes_3d, gt_labels_3d):
        """Generate targets.

        How each output is transformed:

            Each nested list is transposed so that all same-index elements in
            each sub-list (1, ..., N) become the new sub-lists.
                [ [a0, a1, a2, ... ], [b0, b1, b2, ... ], ... ]
                ==> [ [a0, b0, ... ], [a1, b1, ... ], [a2, b2, ... ] ]

            The new transposed nested list is converted into a list of N
            tensors generated by concatenating tensors in the new sub-lists.
                [ tensor0, tensor1, tensor2, ... ]

        Args:
            gt_bboxes_3d (list[:obj:`LiDARInstance3DBoxes`]): Ground
                truth gt boxes.
            gt_labels_3d (list[torch.Tensor]): Labels of boxes.

        Returns:
            Returns:
                tuple[list[torch.Tensor]]: Tuple of target including
                    the following results in order.

                    - list[torch.Tensor]: Heatmap scores.
                    - list[torch.Tensor]: Ground truth boxes.
                    - list[torch.Tensor]: Indexes indicating the
                        position of the valid boxes.
                    - list[torch.Tensor]: Masks indicating which
                        boxes are valid.
        """
        heatmaps, anno_boxes, inds, masks, anno_classes = multi_apply(
            self.get_targets_single, gt_bboxes_3d, gt_labels_3d)
        # Transpose heatmaps
        heatmaps = list(map(list, zip(*heatmaps)))
        heatmaps = [torch.stack(hms_) for hms_ in heatmaps]
        # Transpose anno_boxes
        anno_boxes = list(map(list, zip(*anno_boxes)))
        anno_boxes = [torch.stack(anno_boxes_) for anno_boxes_ in anno_boxes]
        # Transpose inds
        inds = list(map(list, zip(*inds)))
        inds = [torch.stack(inds_) for inds_ in inds]
        # Transpose inds
        masks = list(map(list, zip(*masks)))
        masks = [torch.stack(masks_) for masks_ in masks]
        anno_classes = list(map(list, zip(*anno_classes)))
        anno_classes = [torch.stack(cls_) for cls_ in anno_classes]
        return heatmaps, anno_boxes, inds, masks, anno_classes

    def get_targets_single(self, gt_bboxes_3d, gt_labels_3d):
        """Generate training targets for a single sample (CPU numpy 版)。

        与原始实现数学一致，但把 GT 框处理、高斯半径计算和热图画图全部放在
        CPU numpy 上完成：避免原实现逐框访问 CUDA 标量/逐框 GPU 拷贝导致的
        大量 CPU-GPU 同步（batch16 时这一步原本占整个训练步一半以上时间）。
        loss() 中再统一把生成的 CPU target 搬到预测所在 GPU。
        """
        # GT 全部转到 CPU numpy（只拷贝一次，避免每框同步）
        box_np = np.concatenate(
            (gt_bboxes_3d.gravity_center.detach().cpu().numpy(),
             gt_bboxes_3d.tensor[:, 3:].detach().cpu().numpy()),
            axis=1).astype(np.float32, copy=False)
        label_np = gt_labels_3d.detach().cpu().numpy()

        grid_size_np = np.array(self.train_cfg['grid_size'], dtype=np.int64)
        pc_range_np = np.array(
            self.train_cfg['point_cloud_range'], dtype=np.float32)
        voxel_size_np = np.array(
            self.train_cfg['voxel_size'], dtype=np.float32)
        out_factor = float(self.train_cfg['out_size_factor'])
        feature_map_size = (grid_size_np[:2] // int(out_factor)).tolist()
        fm_h, fm_w = int(feature_map_size[1]), int(feature_map_size[0])
        max_objs = int(self.train_cfg['max_objs'] *
                       self.train_cfg['dense_reg'])
        min_radius = int(self.train_cfg['min_radius'])
        overlap = np.float32(self.train_cfg['gaussian_overlap'])

        # 按任务的类别列表拆分 GT（与原实现相同的 class 顺序）
        task_boxes = []
        task_classes = []
        flag2 = 0
        for class_name in self.class_names:
            tbox_list, tcls_list = [], []
            for cls_offset in range(len(class_name)):
                idx = np.where(label_np == (cls_offset + flag2))[0]
                if idx.size:
                    tbox_list.append(box_np[idx])
                    tcls_list.append(label_np[idx] + 1 - flag2)
            if tbox_list:
                task_boxes.append(np.concatenate(tbox_list, axis=0))
                task_classes.append(
                    np.concatenate(tcls_list, axis=0).astype(np.int64))
            else:
                task_boxes.append(
                    np.zeros((0, box_np.shape[1]), dtype=np.float32))
                task_classes.append(np.zeros((0,), dtype=np.int64))
            flag2 += len(class_name)

        heatmaps, anno_boxes, inds, masks = [], [], [], []
        anno_classes = []
        n_dim = 10 if self.with_velocity else 8
        for idx, _ in enumerate(self.task_heads):
            num_cls = len(self.class_names[idx])
            boxes = task_boxes[idx]
            classes = task_classes[idx]
            heatmap = np.zeros((num_cls, fm_h, fm_w), dtype=np.float32)
            anno_box = np.zeros((max_objs, n_dim), dtype=np.float32)
            ind = np.zeros((max_objs,), dtype=np.int64)
            mask = np.zeros((max_objs,), dtype=np.uint8)
            anno_cls = np.zeros((max_objs,), dtype=np.int64)

            num_objs = min(boxes.shape[0], max_objs)
            if num_objs > 0:
                boxes = boxes[:num_objs]
                classes = classes[:num_objs]
                width = boxes[:, 3] / voxel_size_np[0] / out_factor
                length = boxes[:, 4] / voxel_size_np[1] / out_factor
                # gaussian_radius 向量化（与 mmdet3d.core.utils.gaussian 一致）
                h = length.astype(np.float32)
                w = width.astype(np.float32)
                a1 = np.float32(1.0)
                b1 = h + w
                c1 = w * h * (np.float32(1.0) - overlap) / (
                    np.float32(1.0) + overlap)
                sq1 = np.sqrt(b1 * b1 - np.float32(4.0) * a1 * c1)
                r1 = (b1 + sq1) * np.float32(0.5)
                a2 = np.float32(4.0)
                b2 = np.float32(2.0) * (h + w)
                c2 = (np.float32(1.0) - overlap) * w * h
                sq2 = np.sqrt(b2 * b2 - np.float32(4.0) * a2 * c2)
                r2 = (b2 + sq2) * np.float32(0.5)
                a3 = np.float32(4.0) * overlap
                b3 = np.float32(-2.0) * overlap * (h + w)
                c3 = (overlap - np.float32(1.0)) * w * h
                sq3 = np.sqrt(b3 * b3 - np.float32(4.0) * a3 * c3)
                r3 = (b3 + sq3) * np.float32(0.5)
                rmin = np.minimum(np.minimum(r1, r2), r3)
                radius = np.maximum(
                    min_radius, np.trunc(rmin).astype(np.int64)).astype(
                        np.int32)

                coor_x = (boxes[:, 0] - pc_range_np[0]) / \
                    voxel_size_np[0] / out_factor
                coor_y = (boxes[:, 1] - pc_range_np[1]) / \
                    voxel_size_np[1] / out_factor
                center = np.stack((coor_x, coor_y), axis=1).astype(np.float32)
                center_int = center.astype(np.int32)
                valid = ((center_int[:, 0] >= 0) &
                         (center_int[:, 0] < feature_map_size[0]) &
                         (center_int[:, 1] >= 0) &
                         (center_int[:, 1] < feature_map_size[1]))
                valid_ks = np.where(valid)[0]
                if valid_ks.size:
                    v_center = center[valid_ks]
                    v_ci = center_int[valid_ks]
                    v_cls = classes[valid_ks] - 1
                    v_rad = radius[valid_ks]
                    # 热图：逐框在 numpy 上画（核按直径缓存，patch 很小）
                    for j in range(valid_ks.size):
                        x = int(v_ci[j, 0])
                        y = int(v_ci[j, 1])
                        rad = int(v_rad[j])
                        cls_id = int(v_cls[j])
                        diameter = 2 * rad + 1
                        gaussian = _get_gaussian_kernel(diameter)
                        left = min(x, rad)
                        right = min(fm_w - x, rad + 1)
                        top = min(y, rad)
                        bottom = min(fm_h - y, rad + 1)
                        hm_patch = heatmap[cls_id, y - top:y + bottom,
                                           x - left:x + right]
                        g_patch = gaussian[rad - top:rad + bottom,
                                           rad - left:rad + right]
                        np.maximum(hm_patch, g_patch, out=hm_patch)

                    # 回归目标
                    offset = v_center - v_ci.astype(np.float32)
                    z = boxes[valid_ks, 2]
                    box_dim = boxes[valid_ks, 3:6]
                    if self.norm_bbox:
                        box_dim = np.log(box_dim)
                    rot = boxes[valid_ks, 6]
                    sin_r = np.sin(rot).astype(np.float32)
                    cos_r = np.cos(rot).astype(np.float32)
                    if self.with_velocity:
                        vx = boxes[valid_ks, 7]
                        vy = boxes[valid_ks, 8]
                        anno = np.stack(
                            (offset[:, 0], offset[:, 1], z,
                             box_dim[:, 0], box_dim[:, 1], box_dim[:, 2],
                             sin_r, cos_r, vx, vy), axis=1).astype(np.float32)
                    else:
                        anno = np.stack(
                            (offset[:, 0], offset[:, 1], z,
                             box_dim[:, 0], box_dim[:, 1], box_dim[:, 2],
                             sin_r, cos_r), axis=1).astype(np.float32)
                    anno_box[valid_ks] = anno
                    ind[valid_ks] = v_ci[:, 1] * feature_map_size[0] + \
                        v_ci[:, 0]
                    mask[valid_ks] = 1
                    anno_cls[valid_ks] = v_cls

            heatmaps.append(torch.from_numpy(heatmap))
            anno_boxes.append(torch.from_numpy(anno_box))
            inds.append(torch.from_numpy(ind))
            masks.append(torch.from_numpy(mask))
            anno_classes.append(torch.from_numpy(anno_cls))
        return heatmaps, anno_boxes, inds, masks, anno_classes

    def _decode_boxes_for_iou(self, box, ind, fm_w, out_factor, voxel_size,
                              pc_range):
        """把中心点编码的预测/目标解码成 [x,y,z,w,l,h,yaw]（米制）。

        与 CenterPointBBoxCoder.decode 的坐标定义保持一致；仅用于训练阶段
        IoU loss，不参与推理。
        """
        cell_x = (ind % fm_w).float()
        cell_y = (ind // fm_w).float()
        stride_x = float(out_factor) * float(voxel_size[0])
        stride_y = float(out_factor) * float(voxel_size[1])
        x = (cell_x + box[:, 0]) * stride_x + float(pc_range[0])
        y = (cell_y + box[:, 1]) * stride_y + float(pc_range[1])
        z = box[:, 2]
        if self.norm_bbox:
            dims = torch.exp(box[:, 3:6].clamp(min=-5.0, max=5.0))
        else:
            dims = box[:, 3:6]
        yaw = torch.atan2(box[:, 6], box[:, 7])
        return torch.cat(
            [torch.stack([x, y, z], dim=1), dims, yaw.unsqueeze(1)], dim=1)

    @staticmethod
    def _box_aabb(box):
        """旋转 3D 框的轴对齐包围盒 x/y/z min-max（用于 GIoU）。"""
        x, y, z, w, l, h, yaw = box.split(1, dim=1)
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        wx, ly = 0.5 * w, 0.5 * l
        # 与 diff_iou_rotated 的 box2corners 相同的四角顺序
        lx = torch.cat([wx, -wx, -wx, wx], dim=1)
        lyc = torch.cat([ly, ly, -ly, -ly], dim=1)
        cx = x + lx * cos - lyc * sin
        cy = y + lx * sin + lyc * cos
        xmin = cx.min(dim=1).values
        xmax = cx.max(dim=1).values
        ymin = cy.min(dim=1).values
        ymax = cy.max(dim=1).values
        z = z.reshape(-1)
        h = h.reshape(-1)
        zmin = z - 0.5 * h
        zmax = z + 0.5 * h
        return xmin, xmax, ymin, ymax, zmin, zmax

    def _rotated_iou_loss(self, pred_box, target_box, weight, avg_factor):
        """成对旋转 3D box 的 IoU/GIoU loss（支持 class weight）。"""
        iou = diff_iou_rotated_3d(
            pred_box.unsqueeze(0), target_box.unsqueeze(0))[0].clamp(0.0, 1.0)
        if self.iou_loss_type == 'iou':
            loss = 1.0 - iou
        else:
            p = self._box_aabb(pred_box)
            t = self._box_aabb(target_box)
            ex_min = torch.minimum(p[0], t[0])
            ex_max = torch.maximum(p[1], t[1])
            ey_min = torch.minimum(p[2], t[2])
            ey_max = torch.maximum(p[3], t[3])
            ez_min = torch.minimum(p[4], t[4])
            ez_max = torch.maximum(p[5], t[5])
            c_vol = ((ex_max - ex_min).clamp(min=1e-4) *
                     (ey_max - ey_min).clamp(min=1e-4) *
                     (ez_max - ez_min).clamp(min=1e-4))
            p_vol = pred_box[:, 3] * pred_box[:, 4] * pred_box[:, 5]
            t_vol = target_box[:, 3] * target_box[:, 4] * target_box[:, 5]
            # 已知 iou=inter/union 且 union=p_vol+t_vol-inter
            union = (p_vol + t_vol) / (1.0 + iou).clamp(min=1e-6)
            giou = iou - (c_vol - union) / c_vol
            loss = 1.0 - giou
        loss = loss * weight
        return loss.sum() / avg_factor

    def loss(self, gt_bboxes_3d, gt_labels_3d, preds_dicts, **kwargs):
        """Loss function for CenterHead.

        Args:
            gt_bboxes_3d (list[:obj:`LiDARInstance3DBoxes`]): Ground
                truth gt boxes.
            gt_labels_3d (list[torch.Tensor]): Labels of boxes.
            preds_dicts (dict): Output of forward function.

        Returns:
            dict[str:torch.Tensor]: Loss of heatmap and bbox of each task.
        """
        heatmaps, anno_boxes, inds, masks, anno_classes = self.get_targets(
            gt_bboxes_3d, gt_labels_3d)
        loss_dict = dict()
        if not self.task_specific:
            loss_dict['loss'] = 0
        # CPU 生成的目标搬到预测所在设备（heatmap 等形状很小，传输开销可忽略）
        target_device = preds_dicts[0][0]['heatmap'].device
        for task_id, preds_dict in enumerate(preds_dicts):
            # heatmap focal loss
            preds_dict[0]['heatmap'] = clip_sigmoid(preds_dict[0]['heatmap'])
            heatmap_t = heatmaps[task_id].to(target_device)
            num_pos = float(heatmaps[task_id].eq(1).float().sum().item())
            cls_avg_factor = torch.clamp(
                reduce_mean(heatmap_t.new_tensor(num_pos)),
                min=1).item()
            if self.class_weight is not None:
                cw = self.class_weight
                if len(cw) > 0 and isinstance(cw[0], (list, tuple)):
                    cw = cw[task_id]
                cw = heatmap_t.new_tensor(cw).view(1, -1, 1, 1)
                # 归一化到均值 1，保持 heatmap loss 总体尺度不变
                cw = cw / cw.mean()
                w = cw.expand_as(heatmap_t)
                loss_heatmap = self.loss_cls(
                    preds_dict[0]['heatmap'],
                    heatmap_t,
                    weight=w,
                    avg_factor=cls_avg_factor)
            else:
                loss_heatmap = self.loss_cls(
                    preds_dict[0]['heatmap'],
                    heatmap_t,
                    avg_factor=cls_avg_factor)
            target_box = anno_boxes[task_id].to(target_device)
            ind = inds[task_id].to(target_device)
            mask_t = masks[task_id].to(target_device)
            anno_cls_t = anno_classes[task_id].to(target_device)
            # reconstruct the anno_box from multiple reg heads
            preds_dict[0]['anno_box'] = torch.cat(
                (
                    preds_dict[0]['reg'],
                    preds_dict[0]['height'],
                    preds_dict[0]['dim'],
                    preds_dict[0]['rot'],
                    preds_dict[0]['vel'],
                ),
                dim=1,
            )

            # Regression loss for dimension, offset, height, rotation
            num = mask_t.float().sum()
            pred = preds_dict[0]['anno_box'].permute(0, 2, 3, 1).contiguous()
            pred = pred.view(pred.size(0), -1, pred.size(3))
            pred = self._gather_feat(pred, ind) # 整张网格上的预测 与 每个GT的回归目标 对应起来
            mask = mask_t.unsqueeze(2).expand_as(target_box).float()
            num = torch.clamp(
                reduce_mean(num.detach().to(target_box)), min=1e-4).item()
            isnotnan = (~torch.isnan(target_box)).float()
            mask *= isnotnan
            code_weights = self.train_cfg['code_weights']
            bbox_weights = mask * mask.new_tensor(code_weights)
            if self.reg_class_weight is not None:
                rw = self.reg_class_weight
                if len(rw) > 0 and isinstance(rw[0], (list, tuple)):
                    rw = rw[task_id]
                rw = target_box.new_tensor(rw)
                rw = rw[anno_cls_t].view(target_box.size(0), target_box.size(1), 1)
                bbox_weights = bbox_weights * rw
            if self.task_specific:
                name_list = ['xy', 'z', 'whl', 'yaw', 'vel']
                clip_index = [0, 2, 3, 6, 8, 10]
                for reg_task_id in range(len(name_list)):
                    pred_tmp = pred[
                        ...,
                        clip_index[reg_task_id]:clip_index[reg_task_id + 1]]
                    target_box_tmp = target_box[
                        ...,
                        clip_index[reg_task_id]:clip_index[reg_task_id + 1]]
                    bbox_weights_tmp = bbox_weights[
                        ...,
                        clip_index[reg_task_id]:clip_index[reg_task_id + 1]]
                    loss_bbox_tmp = self.loss_bbox(
                        pred_tmp,
                        target_box_tmp,
                        bbox_weights_tmp,
                        avg_factor=(num + 1e-4))
                    loss_dict[f'task{task_id}.loss_%s' %
                              (name_list[reg_task_id])] = loss_bbox_tmp
                loss_dict[f'task{task_id}.loss_heatmap'] = loss_heatmap
            else:
                loss_bbox = self.loss_bbox(
                    pred, target_box, bbox_weights, avg_factor=num)
                loss_dict['loss'] += loss_bbox
                loss_dict['loss'] += loss_heatmap

            # 可选：解码后 3D box 的旋转 IoU/GIoU loss（仅训练，推理图不变）
            if self.iou_loss_weight > 0:
                valid = (mask_t > 0) & torch.isfinite(target_box).all(dim=-1) & \
                    torch.isfinite(pred).all(dim=-1)
                if valid.any():
                    pred_v = pred[valid]
                    target_v = target_box[valid]
                    ind_v = ind[valid]
                    cls_v = anno_cls_t[valid]
                    grid_size = self.train_cfg['grid_size']
                    out_factor = float(self.train_cfg['out_size_factor'])
                    fm_w = int(grid_size[0]) // int(out_factor)
                    voxel_size = self.train_cfg['voxel_size']
                    pc_range = self.train_cfg['point_cloud_range']
                    pred_box = self._decode_boxes_for_iou(
                        pred_v, ind_v, fm_w, out_factor, voxel_size, pc_range)
                    tgt_box = self._decode_boxes_for_iou(
                        target_v, ind_v, fm_w, out_factor, voxel_size,
                        pc_range)
                    if self.reg_class_weight is not None:
                        rw = self.reg_class_weight
                        if len(rw) > 0 and isinstance(rw[0], (list, tuple)):
                            rw = rw[task_id]
                        w_iou = target_v.new_tensor(rw)[cls_v]
                    else:
                        w_iou = target_v.new_tensor(1.0).expand(cls_v.numel())
                    loss_iou = self._rotated_iou_loss(
                        pred_box, tgt_box, w_iou, num + 1e-4)
                    loss_dict[f'task{task_id}.loss_iou'] = \
                        loss_iou * self.iou_loss_weight
                else:
                    loss_dict[f'task{task_id}.loss_iou'] = \
                        pred.sum() * 0.0

        return loss_dict

    def get_bboxes(self, preds_dicts, img_metas, img=None, rescale=False):
        """Generate bboxes from bbox head predictions.

        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.

        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """
        rets = []
        for task_id, preds_dict in enumerate(preds_dicts):
            batch_size = preds_dict[0]['heatmap'].shape[0]
            batch_heatmap = preds_dict[0]['heatmap'].sigmoid()

            batch_reg = preds_dict[0]['reg']
            batch_hei = preds_dict[0]['height']

            if self.norm_bbox:
                batch_dim = torch.exp(preds_dict[0]['dim'])
            else:
                batch_dim = preds_dict[0]['dim']

            batch_rots = preds_dict[0]['rot'][:, 0].unsqueeze(1)
            batch_rotc = preds_dict[0]['rot'][:, 1].unsqueeze(1)

            if 'vel' in preds_dict[0]:
                batch_vel = preds_dict[0]['vel']
            else:
                batch_vel = None
            temp = self.bbox_coder.decode(
                batch_heatmap,
                batch_rots,
                batch_rotc,
                batch_hei,
                batch_dim,
                batch_vel,
                reg=batch_reg,
                task_id=task_id)
            batch_reg_preds = [box['bboxes'] for box in temp]
            batch_cls_preds = [box['scores'] for box in temp]
            batch_cls_labels = [box['labels'] for box in temp]
            nms_type = self.test_cfg.get('nms_type')
            if isinstance(nms_type, list):
                nms_type = nms_type[task_id]
            if nms_type == 'circle':
                ret_task = []
                for i in range(batch_size):
                    boxes3d = temp[i]['bboxes']
                    scores = temp[i]['scores']
                    labels = temp[i]['labels']
                    centers = boxes3d[:, [0, 1]]
                    boxes = torch.cat([centers, scores.view(-1, 1)], dim=1)
                    keep = torch.tensor(
                        circle_nms(
                            boxes.detach().cpu().numpy(),
                            self.test_cfg['min_radius'][task_id],
                            post_max_size=self.test_cfg['post_max_size']),
                        dtype=torch.long,
                        device=boxes.device)

                    boxes3d = boxes3d[keep]
                    scores = scores[keep]
                    labels = labels[keep]
                    ret = dict(bboxes=boxes3d, scores=scores, labels=labels)
                    ret_task.append(ret)
                rets.append(ret_task)
            else:
                rets.append(
                    self.get_task_detections(batch_cls_preds, batch_reg_preds,
                                             batch_cls_labels, img_metas,
                                             task_id))

        # Merge branches results
        num_samples = len(rets[0])

        ret_list = []
        for i in range(num_samples):
            for k in rets[0][i].keys():
                if k == 'bboxes':
                    bboxes = torch.cat([ret[i][k] for ret in rets])
                    bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
                    bboxes = img_metas[i]['box_type_3d'](
                        bboxes, self.bbox_coder.code_size)
                elif k == 'scores':
                    scores = torch.cat([ret[i][k] for ret in rets])
                elif k == 'labels':
                    flag = 0
                    for j, num_class in enumerate(self.num_classes):
                        rets[j][i][k] += flag
                        flag += num_class
                    labels = torch.cat([ret[i][k].int() for ret in rets])
            ret_list.append([bboxes, scores, labels])
        return ret_list

    def get_task_detections(self, batch_cls_preds,
                            batch_reg_preds, batch_cls_labels, img_metas,
                            task_id):
        """Rotate nms for each task.

        Args:
            batch_cls_preds (list[torch.Tensor]): Prediction score with the
                shape of [N].
            batch_reg_preds (list[torch.Tensor]): Prediction bbox with the
                shape of [N, 9].
            batch_cls_labels (list[torch.Tensor]): Prediction label with the
                shape of [N].
            img_metas (list[dict]): Meta information of each sample.

        Returns:
            list[dict[str: torch.Tensor]]: contains the following keys:

                -bboxes (torch.Tensor): Prediction bboxes after nms with the
                    shape of [N, 9].
                -scores (torch.Tensor): Prediction scores after nms with the
                    shape of [N].
                -labels (torch.Tensor): Prediction labels after nms with the
                    shape of [N].
        """
        predictions_dicts = []
        for i, (box_preds, cls_preds, cls_labels) in enumerate(
                zip(batch_reg_preds, batch_cls_preds, batch_cls_labels)):
            default_val = [1.0 for _ in range(len(self.task_heads))]
            factor = self.test_cfg.get('nms_rescale_factor',
                                       default_val)[task_id]
            if isinstance(factor, list):
                for cid in range(len(factor)):
                    box_preds[cls_labels == cid, 3:6] = \
                        box_preds[cls_labels == cid, 3:6] * factor[cid]
            else:
                box_preds[:, 3:6] = box_preds[:, 3:6] * factor

            # Apply NMS in birdeye view
            top_labels = cls_labels.long()
            top_scores = cls_preds.squeeze(-1) if cls_preds.shape[0]>1 \
                else cls_preds

            if top_scores.shape[0] != 0:
                boxes_for_nms = img_metas[i]['box_type_3d'](
                    box_preds[:, :], self.bbox_coder.code_size).bev
                # the nms in 3d detection just remove overlap boxes.
                if isinstance(self.test_cfg['nms_thr'], list):
                    nms_thresh = self.test_cfg['nms_thr'][task_id]
                else:
                    nms_thresh = self.test_cfg['nms_thr']
                selected = nms_bev(
                    boxes_for_nms,
                    top_scores,
                    thresh=nms_thresh,
                    pre_max_size=self.test_cfg['pre_max_size'],
                    post_max_size=self.test_cfg['post_max_size'],
                    xyxyr2xywhr=False)
            else:
                selected = []

            if isinstance(factor, list):
                for cid in range(len(factor)):
                    box_preds[top_labels == cid, 3:6] = \
                        box_preds[top_labels == cid, 3:6] / factor[cid]
            else:
                box_preds[:, 3:6] = box_preds[:, 3:6] / factor

            # if selected is not None:
            selected_boxes = box_preds[selected]
            selected_labels = top_labels[selected]
            selected_scores = top_scores[selected]

            # finally generate predictions.
            if selected_boxes.shape[0] != 0:
                predictions_dict = dict(
                    bboxes=selected_boxes,
                    scores=selected_scores,
                    labels=selected_labels)
            else:
                dtype = batch_reg_preds[0].dtype
                device = batch_reg_preds[0].device
                predictions_dict = dict(
                    bboxes=torch.zeros([0, self.bbox_coder.code_size],
                                       dtype=dtype,
                                       device=device),
                    scores=torch.zeros([0], dtype=dtype, device=device),
                    labels=torch.zeros([0],
                                       dtype=top_labels.dtype,
                                       device=device))

            predictions_dicts.append(predictions_dict)
        return predictions_dicts
