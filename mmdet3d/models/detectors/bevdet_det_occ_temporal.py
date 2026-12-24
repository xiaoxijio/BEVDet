# Copyright (c) Phigent Robotics. All rights reserved.
"""ep3：在 BEVDetDetOcc 的单帧检测+占用联合网络上加入共享 BEV 时序融合。

时序融合放在 ``bev_encoder`` 之前（64 通道 raw BEV）：
  * 当前帧走正常前向，得到 raw BEV + depth；
  * 上一帧由数据集提供相邻关键帧图像及外参，在 ``torch.no_grad()`` 下走同一
    单帧主干得到上一帧 raw BEV（与部署时缓存上一帧单帧 BEV 的语义一致，不
    做跨帧 BPTT）；
  * 用当前/上一帧 ego2global 计算相对 ego 运动，并结合同一份 bda 增广矩阵，
    通过标准 Gather 双线性 warp 把上一帧 BEV 对齐到当前帧；
  * 零初始化门控残差融合后，送入原有共享 ``bev_encoder``，产生 128 通道共享
    BEV 特征，再同时送往检测头和占用头。

首帧（has_prev=0）时融合残差乘以 0，严格退化为单帧 r1；模块初始 out_conv
也为 0，因此 warm-start r1 时初始 forward 与 r1 数学等价。
"""
import torch

from mmdet.models import DETECTORS
from .. import builder
from .bevdet_det_occ import BEVDetDetOcc


@DETECTORS.register_module()
class BEVDetDetOccTemporal(BEVDetDetOcc):
    """带共享 BEV 特征级时序融合的检测+占用联合检测器。"""

    def __init__(self, temporal_fusion=None, **kwargs):
        """
        参数：
            temporal_fusion (dict|None): 时序融合模块配置（BEVTemporalFusion）；
                为 None 时退化为普通单帧 BEVDetDetOcc。
            **kwargs: 透传给 BEVDetDetOcc。
        """
        super(BEVDetDetOccTemporal, self).__init__(**kwargs)
        self.temporal_fusion = builder.build_neck(temporal_fusion) \
            if temporal_fusion is not None else None

    def _extract_single_bev(self, img_inputs, with_grad=True):
        """用单帧图像输入跑主干 + view transformer，返回 raw BEV 和 depth。"""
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

    def extract_img_feat(self, img, img_metas, **kwargs):
        """提取当前帧 BEV，融合上一帧对齐 BEV 后过共享 bev_encoder。

        参数：
            img (tuple): 当前帧 7 元组
                (imgs, sensor2egos, ego2globals, intrins, post_rots,
                 post_trans, bda)。
            img_metas: 图像元信息。
            **kwargs: 包含数据集给出的 ``prev_img_inputs``：
                (prev_imgs, prev_sensor2egos, prev_ego2globals,
                 prev_intrins, prev_post_rots, prev_post_trans, has_prev)。
                没有该键时（例如单帧调试/导出）退化为普通单帧路径。
        """
        prev_inputs = kwargs.get('prev_img_inputs', None)
        if self.temporal_fusion is None or prev_inputs is None:
            return super(BEVDetDetOccTemporal, self).extract_img_feat(
                img, img_metas, **kwargs)

        # 验证阶段的 MultiScaleFlipAug3D 会把输入再包一层长度为 1 的列表
        # （[prev_img_inputs]），这里统一解开；训练阶段则是直接的长度为 7 的
        # 序列（每项带 batch 维）
        while (isinstance(prev_inputs, (list, tuple))
               and len(prev_inputs) == 1
               and isinstance(prev_inputs[0], (list, tuple))):
            prev_inputs = prev_inputs[0]

        bda = img[6]
        (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr, prev_ptt,
         has_prev) = prev_inputs
        # 上一帧使用同一份 bda，保证当前/上一帧 raw BEV 处于同一增强坐标系
        prev_full = (prev_imgs, prev_s2e, prev_e2g, prev_intr, prev_ptr,
                     prev_ptt, bda)

        # 先算上一帧（no_grad，模拟部署端缓存的上一帧单帧 BEV），再算当前帧
        prev_raw, _, prev_parsed = self._extract_single_bev(
            prev_full, with_grad=False)
        curr_raw, depth, curr_parsed = self._extract_single_bev(
            img, with_grad=True)

        # prepare_inputs 返回 [imgs, sensor2keyegos, ego2globals, intrins,
        # post_rots, post_trans, bda]，这里取每帧 cam0 的 ego2global 位姿
        curr_e2g = curr_parsed[2][:, 0]
        prev_e2g = prev_parsed[2][:, 0]
        warp_mat = self.temporal_fusion.build_warp_matrix(
            curr_e2g, prev_e2g, bda)

        fused_raw = self.temporal_fusion(
            curr_raw, prev_raw, warp_mat, has_prev)
        bev_feat = self.bev_encoder(fused_raw)
        return [bev_feat], depth
