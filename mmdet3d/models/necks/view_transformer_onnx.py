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
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import force_fp32
from torch.cuda.amp.autocast_mode import autocast
from torch.utils.checkpoint import checkpoint

from ..builder import NECKS
from .view_transformer import LSSViewTransformer


class _DepthResidualBlock(nn.Module):
    """depth_net 前接的轻量 3x3 Conv(C->C) 残差块（r4 配置使用）。

    结构：out = x + Conv3x3(ReLU(x))，其中 3x3 Conv 零初始化。
    初始时残差输出为 0，整个网络 forward 与 r1 完全一致；训练过程中学习
    空间上下文残差。全部为标准算子（Conv/ReLU/Add）。
    """

    def __init__(self, channels):
        super(_DepthResidualBlock, self).__init__()
        self.act = nn.ReLU(inplace=False)
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=True)
        # 零初始化残差分支，保证初始为恒等映射
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def init_weights(self):
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return x + self.conv(self.act(x))


@NECKS.register_module()
class LSSViewTransformerOnnx(LSSViewTransformer):

    def __init__(self, depth_pre_residual=False, depth_grad_detach=False,
                 **kwargs):
        """
        参数：
            depth_pre_residual (bool): 是否在 1x1 depth_net 之前加一个
                3x3 Conv(in_channels->in_channels) 残差块（r4 使用）。
                默认 False，与 r1 完全一致。
            depth_grad_detach (bool): 深度监督是否使用 detach 后的共享特征
                单独计算 depth logits。开启后 depth loss 的梯度只更新
                ``depth_net``，不回传到 backbone/FPN/view transformer 的
                共享特征，避免深度监督扰动检测/占用主任务（ep2 改进方法）。
                默认 False，不影响原单帧/时序路径。
            **kwargs: 透传给父类 LSSViewTransformer 的参数。
        """
        super(LSSViewTransformerOnnx, self).__init__(**kwargs)
        self.depth_pre_residual = depth_pre_residual
        self.depth_grad_detach = depth_grad_detach
        self._depth_aux_logits = None
        if depth_pre_residual:
            self.depth_pre = _DepthResidualBlock(self.in_channels)
        else:
            self.depth_pre = None

    def forward(self, input, depth_from_lidar=None):
        """前向返回 (bev_feat, depth_logits)。

        注意：第二个返回值为 **未经过 softmax 的 depth logits**，供
        ``get_depth_loss`` 用数值稳定的 softmax cross entropy 计算深度监督；
        view_transform 内部仍然使用 softmax 概率做 voxel pooling，数学上与
        原实现完全一致（推理图不包含 depth loss，导出不受影响）。
        """
        if self.with_depth_from_lidar:
            # 兼容旧分支：该分支暂未使用 depth 监督，保持父类行为（返回概率）
            return super(LSSViewTransformerOnnx, self).forward(
                input, depth_from_lidar)
        x = input[0]
        B, N, C, H, W = x.shape
        x = x.view(B * N, C, H, W)
        if self.depth_pre is not None:
            # 先过 3x3 残差块（初始恒等），再过原来的 1x1 depth_net
            x = self.depth_pre(x)
        # 可选的 detached 深度监督：用 detach(x) 再过一遍 depth_net，
        # 只让 depth loss 更新 depth_net，不反传到共享 backbone/FPN 特征
        #（避免深度监督像 ep1/r7 那样扰动并过拟合主任务特征）。
        # 只在训练且开启梯度时计算/保存，prev 帧 no_grad 前向不会覆盖它。
        if (self.depth_grad_detach and self.training
                and torch.is_grad_enabled()):
            aux_out = self.depth_net(x.detach())
            self._depth_aux_logits = aux_out[:, :self.D, ...]
        else:
            self._depth_aux_logits = None
        if self.with_cp:
            x = checkpoint(self.depth_net, x)
        else:
            x = self.depth_net(x)
        depth_logits = x[:, :self.D, ...]
        tran_feat = x[:, self.D:self.D + self.out_channels, ...]
        depth_prob = depth_logits.softmax(dim=1)
        bev_feat, _ = self.view_transform(input, depth_prob, tran_feat)
        return bev_feat, depth_logits

    def get_downsampled_gt_depth(self, gt_depths):
        """把每像素的 LiDAR 深度下采样到特征图分辨率并编码为 one-hot 深度 bin。

        输入：
            gt_depths: [B, N, H, W]（原图分辨率，0 表示该像素无有效深度）
        输出：
            [B*N*(H/downsample)*(W/downsample), D] one-hot 目标
        """
        B, N, H, W = gt_depths.shape
        gt_depths = gt_depths.view(B * N, H // self.downsample,
                                   self.downsample, W // self.downsample,
                                   self.downsample, 1)
        gt_depths = gt_depths.permute(0, 1, 3, 5, 2, 4).contiguous()
        gt_depths = gt_depths.view(-1, self.downsample * self.downsample)
        gt_depths_tmp = torch.where(gt_depths == 0.0,
                                    1e5 * torch.ones_like(gt_depths),
                                    gt_depths)
        gt_depths = torch.min(gt_depths_tmp, dim=-1).values
        gt_depths = gt_depths.view(B * N, H // self.downsample,
                                   W // self.downsample)
        if not self.sid:
            gt_depths = (gt_depths - (self.grid_config['depth'][0] -
                                      self.grid_config['depth'][2])) / \
                        self.grid_config['depth'][2]
        else:
            gt_depths = torch.log(gt_depths) - torch.log(
                torch.tensor(self.grid_config['depth'][0]).float())
            gt_depths = gt_depths * (self.D - 1) / torch.log(
                torch.tensor(self.grid_config['depth'][1] - 1.).float() /
                self.grid_config['depth'][0])
            gt_depths = gt_depths + 1.
        gt_depths = torch.where((gt_depths < self.D + 1) & (gt_depths >= 0.0),
                                gt_depths, torch.zeros_like(gt_depths))
        gt_depths = F.one_hot(
            gt_depths.long(), num_classes=self.D + 1).view(-1, self.D + 1)[:,
                                                                           1:]
        return gt_depths.float()

    @force_fp32()
    def get_depth_loss(self, depth_labels, depth_logits):
        """LiDAR 深度监督 loss（训练专用，不影响推理/导出图）。

        使用 softmax cross entropy（输入 raw logits），避免直接对 softmax
        概率做 binary_cross_entropy 时概率接近 0/1 导致梯度爆炸（新
        backbone/FPN 初始特征尺度较大时尤其明显）。

        参数：
            depth_labels (Tensor): [B, N, H_img, W_img] LiDAR 投影深度图。
            depth_logits (Tensor): [B*N, D, H_feat, W_feat] 深度 raw logits。
        返回：
            Tensor: 标量 loss（权重由检测器的 depth_loss_weight 控制）。
        """
        if getattr(self, 'depth_grad_detach', False):
            aux_logits = getattr(self, '_depth_aux_logits', None)
            if aux_logits is not None:
                depth_logits = aux_logits
        self._depth_aux_logits = None
        depth_labels = self.get_downsampled_gt_depth(depth_labels)
        depth_logits = depth_logits.permute(0, 2, 3,
                                            1).contiguous().view(-1, self.D)
        fg_mask = torch.max(depth_labels, dim=1).values > 0.0
        if int(fg_mask.sum().item()) == 0:
            return depth_logits.sum() * 0.0
        depth_labels = depth_labels[fg_mask]
        depth_logits = depth_logits[fg_mask]
        target = depth_labels.argmax(dim=1)
        with autocast(enabled=False):
            depth_loss = F.cross_entropy(
                depth_logits.float(), target, reduction='sum')
            depth_loss = depth_loss / fg_mask.sum().float().clamp(min=1.0)
        return depth_loss

    def voxel_pooling_prepare_v2(self, coor):
        """voxel pooling 前的索引准备（优化版，与父类数值等价）。

        相对父类实现减少大张量构造/搬运（batch16、59 bins 时原始实现每步会
        产生多份 4M 点的 int64/展开 tensor，占用显存且拖慢速度）：
          * 坐标网格索引直接转 int32（原实现先转 int64 再拼 batch_id）；
          * 不再构造 ``ranks_feat`` 的 (B,N,D,H,W) 展开张量，而是根据保留下来的
            点索引直接计算 feat 索引 ``(b*N+n)*H*W + h*W + w``；
          * 不再构造 ``batch_idx`` 并 concat 到 coor 上，直接由原始点索引算出
            batch 编号，从而少一次 4M×4 的 int64 拼接和一次 96MB 的 int64 转换；
          * 输出仍是 int32 的 ranks_* / interval_*，与父类接口一致。
        """
        B, N, D, H, W, _ = coor.shape
        num_points = B * N * D * H * W
        num_per_batch = N * D * H * W
        HW = H * W
        device = coor.device
        X = int(self.grid_size[0])
        Y = int(self.grid_size[1])
        Z = int(self.grid_size[2])
        lower = self.grid_lower_bound.to(device)
        interval = self.grid_interval.to(device)
        # (B,N,D,H,W,3) -> (num_points,3) int32（long() 截断行为与 int32 相同）
        coor = ((coor - lower) / interval).to(torch.int32).view(
            num_points, 3)
        ix = coor[:, 0]
        iy = coor[:, 1]
        iz = coor[:, 2]
        kept = ((ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) &
                (iz >= 0) & (iz < Z))
        idx = torch.nonzero(kept, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return None, None, None, None, None
        coor = coor.index_select(0, idx)                  # (N_kept, 3) int32
        ranks_depth = idx.to(torch.int32)                 # 原实现为 int32
        ranks_feat = ((idx // (D * HW)) * HW +
                      (idx % HW)).to(torch.int32)
        batch_idx = torch.div(
            idx, num_per_batch, rounding_mode='floor').to(torch.int32)
        ranks_bev = (batch_idx * (Z * Y * X) + coor[:, 2] * (Y * X) +
                     coor[:, 1] * X + coor[:, 0])
        order = ranks_bev.argsort()
        ranks_bev = ranks_bev.index_select(0, order)
        ranks_depth = ranks_depth.index_select(0, order)
        ranks_feat = ranks_feat.index_select(0, order)

        starts = torch.ones(
            ranks_bev.shape[0], device=device, dtype=torch.bool)
        starts[1:] = ranks_bev[1:] != ranks_bev[:-1]
        interval_starts = torch.where(starts)[0].to(torch.int32)
        if interval_starts.numel() == 0:
            return None, None, None, None, None
        interval_lengths = torch.zeros_like(interval_starts)
        interval_lengths[:-1] = (
            interval_starts[1:] - interval_starts[:-1])
        interval_lengths[-1] = ranks_bev.shape[0] - interval_starts[-1]
        return (ranks_bev.to(torch.int32).contiguous(),
                ranks_depth.to(torch.int32).contiguous(),
                ranks_feat.to(torch.int32).contiguous(),
                interval_starts.contiguous(),
                interval_lengths.contiguous())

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
        ranks_depth = ranks_depth.long()
        ranks_feat = ranks_feat.long()
        d_sel = depth_flat.index_select(0, ranks_depth)  # (N_kept,)
        # (B, N, C, H, W) -> (B, N, H, W, C) -> (B*N*H*W, C)
        feat_flat = feat.permute(0, 1, 3, 4, 2).reshape(-1, C)
        f_sel = feat_flat.index_select(0, ranks_feat)    # (N_kept, C)
        # 加权后转置为 (C, N_kept)，沿最后一维做 cumsum（GPU 上快约 6 倍）
        sel = (f_sel * d_sel.unsqueeze(1)).t().contiguous()     # (C, N_kept)

        cs = sel.cumsum(dim=1)                                  # (C, N_kept)
        # 每个体素分组最后一个点在 cumsum 中的位置
        interval_starts = interval_starts.long()
        interval_lengths = interval_lengths.long()
        ends = interval_starts + interval_lengths - 1
        group_ends = cs.index_select(1, ends)                   # (C, N_vox)
        # 组内求和 = cumsum 在分组末尾处差分，仍保持 (C, N_vox)
        sums = torch.cat([group_ends[:, :1],
                          group_ends[:, 1:] - group_ends[:, :-1]], dim=1)

        Z = int(self.grid_size[2])
        Y = int(self.grid_size[1])
        X = int(self.grid_size[0])
        rank_starts = ranks_bev[interval_starts].long()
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
