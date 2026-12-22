# Copyright (c) OpenMMLab. All rights reserved.
"""LSS view transformer：与 ONNX 对齐、对编译更友好的 voxel pooling。

优化后的两个 ONNX 模型（``bevdet-efficientnetHz-cbgs-relu6.onnx`` 和
``flashocc_opt.onnx``）没有使用自定义 CUDA 算子实现 BEVPoolv2，而是用如下
标准算子序列：
    volume = depth * feat
    Gather（按 BEV 体素排序后的有效点）-> CumSum(dim=0)
        -> GatherND/Slice/Sub（组内求和）-> ScatterND（写回稠密 BEV 网格）
本子类用 PyTorch 标准算子复现同样的计算，几何索引由
``voxel_pooling_prepare_v2`` 动态生成。它与 ``LSSViewTransformer``
（固定外参导出 ONNX 时）数学等价，且训练/导出阶段都不再依赖自定义 CUDA
``bev_pool_v2`` kernel。

性能优化：
  1) 不再显式构造完整的 ``[B, N, C, D, H, W]`` volume 张量（其中大量点会被
     过滤掉），而是先用 prepare_v2 给出的 ``ranks_depth`` / ``ranks_feat``
     选出有效点的 depth 与 feat，再逐元素相乘；
  2) cumsum 放在转置后的 ``(C, N_kept)`` 布局上沿最后一维做（等价数学，
     PyTorch/GPU 上比沿 dim=0 做快约 6 倍），随后同样用分组末尾差分 + 
     ScatterND(index_copy) 写回 BEV 网格。
整体仍是与 ONNX 相同的标准算子：Gather/Mul/CumSum/Sub/Concat/ScatterND，
不依赖自定义 CUDA 算子；与原始实现数值差异仅为 fp32 累加顺序（相对 ~5e-5）。
"""
import torch

from ..builder import NECKS
from .view_transformer import LSSViewTransformer


@NECKS.register_module()
class LSSViewTransformerOnnx(LSSViewTransformer):

    def pool_by_ranks(self, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                      interval_starts, interval_lengths):
        """使用标准算子完成 voxel pooling。

        参数：
            depth (Tensor): (B, N, D, H, W) 深度概率。
            feat (Tensor): (B, N, C, H, W) 图像特征。
            ranks_depth (Tensor): (N_kept,) 有效点按 BEV 体素排序后的 depth 扁平索引。
            ranks_feat (Tensor): (N_kept,) 对应的 feat 空间位置索引。
            ranks_bev (Tensor): (N_kept,) 排序后的 BEV 体素编号。
            interval_starts (Tensor): (N_vox,) 每个体素分组在排序数组中的起点。
            interval_lengths (Tensor): (N_vox,) 每个体素分组的点数。

        返回：
            Tensor: ``collapse_z=True`` 且 Z==1 时为 (B, C, Y, X)，
            其余情况与父类保持一致（(B, C, Z, Y, X) 或 (B, C*Z, Y, X)）。
        """
        B, N, D, H, W = depth.shape
        C = feat.shape[2]
        # (B, N, D, H, W) -> (B*N*D*H*W,)，与 ranks_depth 的展平顺序一致
        depth_flat = depth.reshape(-1)
        d_sel = depth_flat.index_select(0, ranks_depth.long())  # (N_kept,)
        # (B, N, C, H, W) -> (B, N, H, W, C) -> (B*N*H*W, C)
        feat_flat = feat.permute(0, 1, 3, 4, 2).reshape(-1, C)
        f_sel = feat_flat.index_select(0, ranks_feat.long())    # (N_kept, C)
        # 加权后转置为 (C, N_kept)，沿最后一维做 cumsum（GPU 上快约 6 倍）
        sel = (f_sel * d_sel.unsqueeze(1)).t().contiguous()     # (C, N_kept)

        cs = sel.cumsum(dim=1)                                  # (C, N_kept)
        # 每个体素分组最后一个点在 cumsum 中的位置
        ends = interval_starts.long() + interval_lengths.long() - 1
        group_ends = cs.index_select(1, ends)                   # (C, N_vox)
        # 组内求和 = cumsum 在分组末尾处差分，仍保持 (C, N_vox)
        sums = torch.cat([group_ends[:, :1],
                          group_ends[:, 1:] - group_ends[:, :-1]], dim=1)

        Z = int(self.grid_size[2])
        Y = int(self.grid_size[1])
        X = int(self.grid_size[0])
        rank_starts = ranks_bev[interval_starts.long()].long()
        dense = sums.new_zeros((C, B * Z * Y * X))
        dense = dense.index_copy(1, rank_starts, sums)          # (C, B*Z*Y*X)
        # (C, B, Z, Y, X) -> (B, C, Z, Y, X)
        bev = dense.view(C, B, Z, Y, X).permute(1, 0, 2, 3, 4)
        if self.collapse_z:
            if Z == 1:
                bev = bev.squeeze(2)
            else:
                bev = torch.cat(bev.unbind(dim=2), 1)
        return bev

    def voxel_pooling_v2(self, coor, depth, feat):
        ranks_bev, ranks_depth, ranks_feat, \
            interval_starts, interval_lengths = \
            self.voxel_pooling_prepare_v2(coor)
        if ranks_feat is None:
            print('warning ---> no points within the predefined '
                  'bev receptive field')
            dummy = torch.zeros(size=[
                feat.shape[0], feat.shape[2],
                int(self.grid_size[2]),
                int(self.grid_size[1]),
                int(self.grid_size[0])
            ]).to(feat)
            dummy = torch.cat(dummy.unbind(dim=2), 1)
            return dummy
        return self.pool_by_ranks(depth, feat, ranks_depth, ranks_feat,
                                  ranks_bev, interval_starts,
                                  interval_lengths)
