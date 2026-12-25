# Copyright (c) Phigent Robotics. All rights reserved.
"""时序检测+占用检测器（支持两种时序融合方式）：

1. ``temporal_fusion``（ep2 使用的旧方式）：在 ``bev_encoder`` 之前的
   64 通道 raw BEV 上融合上一帧单帧 raw BEV，融合后再过共享 ``bev_encoder``；
2. ``shared_temporal_fusion``（ep3 使用的新方式）：先过共享 ``bev_encoder``
   得到 128 通道共享 BEV 特征，再融合上一帧融合后的共享 BEV 状态：
   * 共享 BEV 128x128 经卷积下采样到 64x64 状态，warp/融合/缓存都在 64x64
     上进行（缓存约 2MB），时序残差上采样回 128x128 加到当前共享 BEV；
   * 递归状态为上一帧“融合后”的 64x64 状态；
   * 训练使用 3 帧截断展开（t, t-1, t-2）：t-2 帧 down(shared_{t-2}) 作为
     上上帧状态，先 no_grad 计算 fused_{t-1} = fusion(cur64_{t-1},
     warp(prev64_{t-2}))，再计算当前帧融合；推理/验证只需当前帧前向 + 缓存
     上一帧 fused64 状态，不需要重跑上一帧网络；
   * 初始 out_conv 零初始化，融合残差为 0，和非时序单帧输出完全等价；
     首帧/缺少 prev2 时 mask=0 自动退化。
"""
import torch

from mmdet.models import DETECTORS
from .. import builder
from .bevdet_det_occ import BEVDetDetOcc


def _unwrap_nested(x):
    """解开验证阶段 MultiScaleFlipAug3D 产生的单层 [tuple] 包装。"""
    while (isinstance(x, (list, tuple)) and len(x) == 1
           and isinstance(x[0], (list, tuple))):
        x = x[0]
    return x


@DETECTORS.register_module()
class BEVDetDetOccTemporal(BEVDetDetOcc):
    """带共享 BEV 特征级时序融合的检测+占用联合检测器。"""

    def __init__(self, temporal_fusion=None, shared_temporal_fusion=None,
                 **kwargs):
        """
        参数：
            temporal_fusion (dict|None): bev_encoder 之前的 64ch raw BEV
                时序融合配置（ep2）。
            shared_temporal_fusion (dict|None): bev_encoder 之后的 128ch
                共享 BEV 递归时序融合配置（ep3，BEVSharedTemporalFusion）。
            **kwargs: 透传给 BEVDetDetOcc。
        """
        super(BEVDetDetOccTemporal, self).__init__(**kwargs)
        if temporal_fusion is not None and shared_temporal_fusion is not None:
            raise ValueError(
                'temporal_fusion 与 shared_temporal_fusion 不能同时配置')
        self.temporal_fusion = builder.build_neck(temporal_fusion) \
            if temporal_fusion is not None else None
        self.shared_temporal_fusion = builder.build_neck(
            shared_temporal_fusion) \
            if shared_temporal_fusion is not None else None
        # 可被 SequentialControlHook 在训练早期关闭，先单帧预热 backbone/head
        self.use_shared_temporal = True

    def set_temporal_enabled(self, flag):
        self.use_shared_temporal = bool(flag)

    def _extract_single_bev(self, img_inputs, with_grad=True):
        """单帧图像输入 -> raw BEV + depth（ep2 路径）。"""
        if with_grad:
            parsed = self.prepare_inputs(img_inputs)
            x, _ = self.image_encoder(parsed[0])
            bev_feat, depth = self.img_view_transformer([x] + parsed[1:7])
            return bev_feat, depth, parsed
        else:
            with torch.no_grad():
                parsed = self.prepare_inputs(img_inputs)
                x, _ = self.image_encoder(parsed[0])
                bev_feat, _ = self.img_view_transformer([x] + parsed[1:7])
            return bev_feat.detach(), None, parsed

    def _extract_single_shared(self, img_inputs, with_grad=True):
        """单帧图像输入 -> raw BEV + depth +（可选）共享 BEV encoder 输出。"""
        if with_grad:
            parsed = self.prepare_inputs(img_inputs)
            x, _ = self.image_encoder(parsed[0])
            raw_bev, depth = self.img_view_transformer([x] + parsed[1:7])
            shared = self.bev_encoder(raw_bev)
            return raw_bev, depth, parsed, shared
        else:
            with torch.no_grad():
                parsed = self.prepare_inputs(img_inputs)
                x, _ = self.image_encoder(parsed[0])
                raw_bev, _ = self.img_view_transformer([x] + parsed[1:7])
                shared = self.bev_encoder(raw_bev)
            return raw_bev.detach(), None, parsed, shared.detach()

    def extract_img_feat(self, img, img_metas, **kwargs):
        """提取时序 BEV 特征（根据配置走 ep2 或 ep3 融合路径）。"""
        prev_inputs = kwargs.get('prev_img_inputs', None)
        if self.shared_temporal_fusion is not None:
            if prev_inputs is None:
                return super(BEVDetDetOccTemporal, self).extract_img_feat(
                    img, img_metas, **kwargs)
            return self._extract_img_feat_shared(img, img_metas, **kwargs)
        if self.temporal_fusion is None or prev_inputs is None:
            return super(BEVDetDetOccTemporal, self).extract_img_feat(
                img, img_metas, **kwargs)

        prev_inputs = _unwrap_nested(prev_inputs)
        bda = img[6]
        (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr, prev_ptt,
         has_prev) = prev_inputs
        prev_full = (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr,
                     prev_ptt, bda)

        prev_raw, _, prev_parsed = self._extract_single_bev(
            prev_full, with_grad=False)
        curr_raw, depth, curr_parsed = self._extract_single_bev(
            img, with_grad=True)

        curr_e2g = curr_parsed[2][:, 0]
        prev_e2g = prev_parsed[2][:, 0]
        warp_mat = self.temporal_fusion.build_warp_matrix(
            curr_e2g, prev_e2g, bda)
        fused_raw = self.temporal_fusion(
            curr_raw, prev_raw, warp_mat, has_prev)
        bev_feat = self.bev_encoder(fused_raw)
        return [bev_feat], depth

    def _extract_img_feat_shared(self, img, img_metas, **kwargs):
        """ep3：bev_encoder 之后的共享 BEV 递归时序融合（上一帧融合状态）。"""
        if not self.use_shared_temporal:
            # 训练早期时序关闭：直接走单帧，省掉 prev/prev2 两次 no_grad 前向
            _, depth, _, shared_curr = self._extract_single_shared(
                img, with_grad=True)
            return [shared_curr], depth
        prev_inputs = _unwrap_nested(kwargs.get('prev_img_inputs'))
        prev2_inputs = kwargs.get('prev2_img_inputs', None)
        if prev2_inputs is not None:
            prev2_inputs = _unwrap_nested(prev2_inputs)

        bda = img[6]
        (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr, prev_ptt,
         has_prev) = prev_inputs
        prev_full = (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr,
                     prev_ptt, bda)

        # 上上帧只在前向计算上一帧融合状态时使用（no_grad，不进入反传）
        if prev2_inputs is not None:
            (p2_imgs, p2_s2e, p2_e2g, p2_intr, p2_ptr, p2_ptt,
             has_prev2) = prev2_inputs
            prev2_full = (p2_imgs, p2_s2e, p2_e2g, p2_intr, p2_ptr, p2_ptt,
                          bda)
            _, _, prev2_parsed, shared_prev2 = self._extract_single_shared(
                prev2_full, with_grad=False)
        else:
            has_prev2 = None
            prev2_parsed = None
            shared_prev2 = None

        # 上一帧 + 上上帧计算 fused_{t-1} 状态（no_grad/detach，模拟部署缓存）
        with torch.no_grad():
            _, _, prev_parsed, shared_prev = self._extract_single_shared(
                prev_full, with_grad=False)
            cur64_prev = self.shared_temporal_fusion.downsample_feat(
                shared_prev)
            if shared_prev2 is not None:
                cur64_prev2 = self.shared_temporal_fusion.downsample_feat(
                    shared_prev2)
                prev_e2g_prev = prev_parsed[2][:, 0]
                prev2_e2g_prev = prev2_parsed[2][:, 0]
                warp_prev = \
                    self.shared_temporal_fusion.build_warp_matrix(
                        prev_e2g_prev, prev2_e2g_prev, bda)
                prev_fused64, _ = self.shared_temporal_fusion.fuse_state(
                    cur64_prev, cur64_prev2, warp_prev, has_prev2)
            else:
                prev_fused64 = cur64_prev
            prev_fused64 = prev_fused64.detach()

        # 当前帧带梯度前向
        _, depth, curr_parsed, shared_curr = self._extract_single_shared(
            img, with_grad=True)
        curr_e2g = curr_parsed[2][:, 0]
        prev_e2g = prev_parsed[2][:, 0]
        warp_curr = self.shared_temporal_fusion.build_warp_matrix(
            curr_e2g, prev_e2g, bda)
        shared_out, _ = self.shared_temporal_fusion(
            shared_curr, prev_fused64, warp_curr, has_prev)
        return [shared_out], depth
