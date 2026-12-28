# Copyright (c) Phigent Robotics. All rights reserved.
"""共享 BEV 特征级时序融合模块（ep3 使用）。

设计要点：
  1. 融合位置在 ``bev_encoder`` 之前的 64 通道 raw BEV 特征上。当前帧只算
     一次单帧 BEV，上一帧的单帧 BEV 由训练时对相邻帧图像做 no_grad 前向得到，
     部署时直接缓存上一帧 raw BEV（64x128x128），不需要重复跑上一帧网络。
  2. 用 ego-motion 将上一帧 BEV 对齐到当前帧。对齐变换同时考虑 BEV 数据增广
     矩阵 bda（翻转/未来可能加入的旋转缩放），使当前帧和上一帧 BEV 处于同一
     增强坐标系。
  3. 双线性 warp 全部用标准算子实现：坐标计算 + Floor + Clamp + Gather +
     四角权重乘加，不依赖 grid_sample / deformable attention，方便后续导出与
     NPU 编译。
  4. 融合采用零初始化残差门控：
         fused = curr + mask * gate * out_conv(relu(fuse_conv([curr, warp(prev)])))
     其中 out_conv 权重和偏置初始化为 0，因此初始 forward 严格等于单帧 r1；
     首帧没有上一帧时 mask=0，同样退化为单帧。
  5. 融合后的 raw BEV 送入原有共享 ``bev_encoder``，得到的 128 通道共享 BEV
     特征再同时送给检测头和占用头，两个任务共享一份时序特征。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import NECKS


@NECKS.register_module()
class BEVTemporalFusion(nn.Module):
    """BEV 特征级 ego-motion 对齐 + 零初始化残差门控融合。"""

    def __init__(self,
                 channels=64,
                 hidden_channels=64,
                 use_gate=True,
                 bev_x_range=(-51.2, 51.2, 0.8),
                 bev_y_range=(-51.2, 51.2, 0.8)):
        """
        参数：
            channels (int): 输入/输出 raw BEV 特征通道数（r1 为 64）。
            hidden_channels (int): 融合中间层通道数。
            use_gate (bool): 是否使用 sigmoid 门控。
            bev_x_range (tuple): BEV 网格 x 方向 (lower, upper, interval)，
                必须与 view transformer 的 grid_config['x'] 一致。
            bev_y_range (tuple): BEV 网格 y 方向 (lower, upper, interval)，
                必须与 view transformer 的 grid_config['y'] 一致。
        """
        super(BEVTemporalFusion, self).__init__()
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.lower_x = float(bev_x_range[0])
        self.upper_x = float(bev_x_range[1])
        self.interval_x = float(bev_x_range[2])
        self.lower_y = float(bev_y_range[0])
        self.upper_y = float(bev_y_range[1])
        self.interval_y = float(bev_y_range[2])

        self.fuse_conv = nn.Conv2d(
            channels * 2, hidden_channels, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=False)
        self.out_conv = nn.Conv2d(
            hidden_channels, channels, kernel_size=1, bias=True)
        if use_gate:
            self.gate_conv = nn.Conv2d(
                channels * 2, channels, kernel_size=1, bias=True)
        else:
            self.gate_conv = None
        # 零初始化残差输出，保证初始时融合结果严格等于当前帧单帧 BEV
        self.init_weights()

    def init_weights(self):
        """初始化融合层：残差输出置零，其他 1x1 Conv 使用默认初始化。"""
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def build_warp_matrix(self, curr_ego2global, prev_ego2global, bda):
        """计算当前帧 BEV 网格坐标 -> 上一帧 BEV 网格坐标的 3x3 仿射矩阵。

        参数：
            curr_ego2global (Tensor): (B, 4, 4) 当前帧 ego -> global。
            prev_ego2global (Tensor): (B, 4, 4) 上一帧 ego -> global。
            bda (Tensor): (B, 4, 4) 当前/上一帧共用的 BEV 增广矩阵。

        返回：
            Tensor: (B, 3, 3) float32 仿射矩阵 M，满足
                prev_aug_xy = M @ curr_aug_xy
            即当前帧增强坐标系中的一个物理位置，映射到上一帧增强坐标系。
        """
        if curr_ego2global.dim() == 3 and curr_ego2global.shape[0] == 1:
            B = curr_ego2global.shape[0]
        else:
            B = curr_ego2global.shape[0]
        if bda.dim() == 2:
            bda = bda.unsqueeze(0)
        if bda.shape[0] != B:
            bda = bda.expand(B, -1, -1)
        curr = curr_ego2global[:, :3, :3].new_zeros((B, 4, 4))
        curr[:, :3, :] = curr_ego2global[:, :3, :]
        curr[:, 3, 3] = 1.0
        prev = curr_ego2global[:, :3, :3].new_zeros((B, 4, 4))
        prev[:, :3, :] = prev_ego2global[:, :3, :]
        prev[:, 3, 3] = 1.0
        # 当前 ego 坐标 -> 上一 ego 坐标：T = inv(E_prev) @ E_curr
        prev_from_curr = torch.inverse(prev.double()) @ curr.double()
        prev_from_curr = prev_from_curr.float()

        # 只保留 xy 平面（BEV 已 collapse_z），构造成 3x3 齐次变换
        dtype = prev_from_curr.dtype
        device = prev_from_curr.device
        T = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).repeat(B, 1, 1)
        T[:, 0, 0] = prev_from_curr[:, 0, 0]
        T[:, 0, 1] = prev_from_curr[:, 0, 1]
        T[:, 0, 2] = prev_from_curr[:, 0, 3]
        T[:, 1, 0] = prev_from_curr[:, 1, 0]
        T[:, 1, 1] = prev_from_curr[:, 1, 1]
        T[:, 1, 2] = prev_from_curr[:, 1, 3]

        # BEV 增广 G 作用于 ego 坐标：aug = G @ ego
        bda = bda.to(dtype=dtype, device=device)
        G = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).repeat(B, 1, 1)
        G[:, 0, 0] = bda[:, 0, 0]
        G[:, 0, 1] = bda[:, 0, 1]
        G[:, 0, 2] = bda[:, 0, 3]
        G[:, 1, 0] = bda[:, 1, 0]
        G[:, 1, 1] = bda[:, 1, 1]
        G[:, 1, 2] = bda[:, 1, 3]

        # 当前增强坐标 -> 当前 ego -> 上一 ego -> 上一增强坐标
        M = G @ T @ torch.inverse(G)
        return M.float()

    def _bilinear_warp(self, feat, warp_mat, flow=None):
        """用标准 Gather/乘加实现 BEV 特征的双线性 warp（零填充越界）。"""
        B, C, H, W = feat.shape
        device = feat.device
        feat_dtype = feat.dtype
        f = feat.float()
        mat = warp_mat.float()

        # 当前 BEV 网格索引 (x_idx, y_idx)，行对应 y，列对应 x
        ys = torch.arange(H, device=device, dtype=torch.float32)
        xs = torch.arange(W, device=device, dtype=torch.float32)
        gy = ys.view(H, 1).expand(H, W)
        gx = xs.view(1, W).expand(H, W)
        ones = torch.ones_like(gx)
        base_idx = torch.stack((gx, gy, ones), dim=-1).reshape(H * W, 3)

        # 把米制坐标下的 warp 矩阵变换到网格索引坐标系：
        # idx_m = F (lower + interval * idx)，M_idx = inv(F) @ M @ F
        # 直接在索引坐标系计算可避免大坐标相减的浮点误差，也少几次运算
        ix = self.interval_x
        iy = self.interval_y
        F = torch.tensor(
            [[ix, 0.0, self.lower_x],
             [0.0, iy, self.lower_y],
             [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device).unsqueeze(0)
        F_inv = torch.tensor(
            [[1.0 / ix, 0.0, -self.lower_x / ix],
             [0.0, 1.0 / iy, -self.lower_y / iy],
             [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device).unsqueeze(0)
        mat_idx = torch.matmul(F_inv, torch.matmul(mat, F))

        # (B, 3, 3) @ (HW, 3)^T -> (B, 3, HW) -> (B, HW, 3)
        prev_idx = torch.matmul(mat_idx, base_idx.t()).transpose(1, 2)
        w_h = prev_idx[:, :, 2].clamp(min=1e-6)
        # 上一帧 BEV 特征索引：列坐标 u(x)，行坐标 v(y)
        u = prev_idx[:, :, 0] / w_h
        v = prev_idx[:, :, 1] / w_h
        if flow is not None:
            # flow: (B, 2, H, W)，单位为网格像素；通道 0 为 x/列偏移，1 为 y/行偏移
            flow = flow.to(device=u.device, dtype=u.dtype).reshape(B, 2, H * W)
            u = u + flow[:, 0]
            v = v + flow[:, 1]

        u0 = torch.floor(u)
        v0 = torch.floor(v)
        du = u - u0
        dv = v - v0
        u0i = u0.long()
        v0i = v0.long()
        feat_flat = f.reshape(B, C, H * W)

        out = torch.zeros((B, C, H * W), dtype=torch.float32, device=device)
        # 四个邻域角点分别 Gather 后按双线性权重累加
        corners = (
            (0, 0, (1.0 - du) * (1.0 - dv)),
            (1, 0, du * (1.0 - dv)),
            (0, 1, (1.0 - du) * dv),
            (1, 1, du * dv),
        )
        for di, dj, weight in corners:
            ui = u0i + di
            vi = v0i + dj
            # 边界 mask：整数索引 ui>=0 等价于 (-ui)<1，避免导出 OMG 不支持的
            # GreaterOrEqual / And；各条件转 float 后相乘（全部标准算子）
            in_ui_ge = torch.lt(0 - ui, 1)
            in_ui_lt = torch.lt(ui, W)
            in_vi_ge = torch.lt(0 - vi, 1)
            in_vi_lt = torch.lt(vi, H)
            in_bounds = ((in_ui_ge.float() * in_ui_lt.float()) *
                         (in_vi_ge.float() * in_vi_lt.float()))
            ui_c = ui.clamp(0, W - 1)
            vi_c = vi.clamp(0, H - 1)
            idx = (vi_c * W + ui_c).unsqueeze(1).expand(B, C, H * W)
            val = torch.gather(feat_flat, 2, idx)
            w = weight * in_bounds
            out = out + val * w.unsqueeze(1)
        return out.view(B, C, H, W).to(feat_dtype)

    def forward(self, curr_feat, prev_feat, warp_mat, has_prev=None):
        """融合当前帧与对齐后的上一帧 raw BEV 特征。

        参数：
            curr_feat (Tensor): (B, C, H, W) 当前帧单帧 raw BEV。
            prev_feat (Tensor): (B, C, H, W) 上一帧单帧 raw BEV（上一帧 ego 系）。
            warp_mat (Tensor): (B, 3, 3) 当前帧网格 -> 上一帧网格仿射矩阵。
            has_prev (Tensor|None): (B,) 或 (B, 1) 的 0/1 mask；首帧为 0。

        返回：
            Tensor: (B, C, H, W) 融合后的 raw BEV；初始 out_conv=0 时严格等于
            curr_feat。
        """
        B = curr_feat.shape[0]
        prev_aligned = self._bilinear_warp(prev_feat, warp_mat)
        mask = None
        if has_prev is not None:
            mask = has_prev.to(device=curr_feat.device, dtype=curr_feat.dtype)
            mask = mask.reshape(B, 1, 1, 1)
            prev_aligned = prev_aligned * mask

        inp = torch.cat([curr_feat, prev_aligned], dim=1)
        hidden = self.fuse_conv(inp)
        if self.hidden_dw is not None:
            # 零初始化 depthwise 残差，初始等价纯 1x1 融合
            hidden = hidden + self.hidden_dw(hidden)
        delta = self.out_conv(self.act(hidden))
        if self.gate_conv is not None:
            gate = torch.sigmoid(self.gate_conv(inp))
            delta = delta * gate
        if mask is not None:
            # 首帧没有上一帧时强制残差为 0，严格退化为单帧 r1
            delta = delta * mask
        return curr_feat + delta


@NECKS.register_module()
class BEVSharedTemporalFusion(BEVTemporalFusion):
    """bev_encoder 之后的共享 BEV 时序融合（ep3，缓存上一帧融合后的 64x64 状态）。

    数据流：
      curr_shared = bev_encoder(curr_raw)              # [B,128,128,128]
      cur64       = downsample(curr_shared)            # 卷积压缩到 64x64
      prev64      = 上一帧融合后的 64x64 状态（缓存）
      aligned64   = bilinear_warp(prev64, ego/bda)     # 标准 Gather warp
      delta64     = gate_fusion(cur64, aligned64)      # 零初始化残差
      fused64     = cur64 + mask * delta64             # 下一帧递归缓存该状态
      shared_out  = curr_shared + upsample(delta64)    # 残差回填到 128x128
    检测/占用头仍使用 128x128 的高分辨率共享 BEV 特征；时序递归状态为
    64x64x128（fp32 约 2MB），warp/fusion 计算量比 128x128 小约 4 倍。
    """

    def __init__(self,
                 channels=128,
                 hidden_channels=64,
                 use_gate=True,
                 bev_lower=-51.2,
                 bev_upper=51.2,
                 feat_interval=0.8,
                 state_stride=2,
                 use_flow=False,
                 use_hidden_dw=False,
                 **kwargs):
        state_interval = float(feat_interval) * int(state_stride)
        super(BEVSharedTemporalFusion, self).__init__(
            channels=channels,
            hidden_channels=hidden_channels,
            use_gate=use_gate,
            bev_x_range=(bev_lower, bev_upper, state_interval),
            bev_y_range=(bev_lower, bev_upper, state_interval))
        self.state_stride = int(state_stride)
        # state_stride>1 时用轻量下采样：depthwise 3x3 stride2 + pointwise 1x1
        # （无 BN）；state_stride==1 表示直接在共享 BEV 原分辨率（128×128）
        # 上做 warp + 融合，不再降采样/上采样，也不创建下采样参数。
        if self.state_stride > 1:
            self.down_dw = nn.Conv2d(
                channels,
                channels,
                3,
                stride=self.state_stride,
                padding=1,
                groups=channels,
                bias=True)
            self.down_pw = nn.Conv2d(channels, channels, 1, bias=True)
        else:
            self.down_dw = None
            self.down_pw = None
        # 可选：在融合分支 hidden 通道上加一个 depthwise 3x3（零初始化，
        # 初始与纯 1x1 融合等价）；state_stride==1 的 128×128 融合使用。
        self.use_hidden_dw = bool(use_hidden_dw)
        if self.use_hidden_dw:
            self.hidden_dw = nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=True)
            nn.init.zeros_(self.hidden_dw.weight)
            nn.init.zeros_(self.hidden_dw.bias)
        else:
            self.hidden_dw = None
        self.up_mode = 'bilinear'
        # 可选：由当前/对齐后特征预测 2D 残差 flow（像素位移）做运动补偿；
        # 最后一层零初始化，初始 flow=0，严格退化为仅 ego-motion 对齐
        self.use_flow = bool(use_flow)
        if self.use_flow:
            self.flow_conv = nn.Sequential(
                nn.Conv2d(channels * 2, hidden_channels, 1, bias=True),
                nn.ReLU(inplace=False),
                nn.Conv2d(hidden_channels, 2, 1, bias=True))
            nn.init.zeros_(self.flow_conv[-1].weight)
            nn.init.zeros_(self.flow_conv[-1].bias)

    def init_weights(self):
        super(BEVSharedTemporalFusion, self).init_weights()
        if getattr(self, 'use_flow', False) and hasattr(self, 'flow_conv'):
            nn.init.zeros_(self.flow_conv[-1].weight)
            nn.init.zeros_(self.flow_conv[-1].bias)
        if getattr(self, 'use_hidden_dw', False) and hasattr(self,
                                                            'hidden_dw'):
            nn.init.zeros_(self.hidden_dw.weight)
            nn.init.zeros_(self.hidden_dw.bias)

    def downsample_feat(self, feat):
        """state_stride>1 时把共享 BEV 下采样；stride=1 时直接返回原特征。"""
        if self.down_dw is None:
            return feat
        return self.down_pw(self.down_dw(feat))

    def _compute_delta(self, cur64, prev_aligned, has_prev=None):
        """计算 64x64 上的门控残差（零初始化 out_conv 保证初始为 0）。"""
        B = cur64.shape[0]
        inp = torch.cat([cur64, prev_aligned], dim=1)
        if has_prev is not None:
            mask = has_prev.to(device=cur64.device, dtype=cur64.dtype)
            mask = mask.reshape(B, 1, 1, 1)
            prev_aligned = prev_aligned * mask
            inp = torch.cat([cur64, prev_aligned], dim=1)
        hidden = self.fuse_conv(inp)
        if self.hidden_dw is not None:
            # 零初始化 depthwise 残差，初始等价纯 1x1 融合
            hidden = hidden + self.hidden_dw(hidden)
        delta = self.out_conv(self.act(hidden))
        if self.gate_conv is not None:
            delta = delta * torch.sigmoid(self.gate_conv(inp))
        if has_prev is not None:
            delta = delta * mask
        return delta

    def fuse_state(self, cur64, prev_state64, warp_mat, has_prev=None):
        """在 64x64 状态上融合当前帧与上一帧融合状态，返回 (fused64, delta64)。"""
        prev_aligned = self._bilinear_warp(prev_state64, warp_mat)
        if self.use_flow:
            flow_in = torch.cat([cur64, prev_aligned], dim=1)
            flow = 4.0 * torch.tanh(self.flow_conv(flow_in))
            prev_aligned = self._bilinear_warp(
                prev_state64, warp_mat, flow=flow)
        delta = self._compute_delta(cur64, prev_aligned, has_prev)
        return cur64 + delta, delta

    def forward(self, shared_curr, prev_state64, warp_mat, has_prev=None):
        """融合当前共享 BEV 与上一帧融合状态。

        参数：
            shared_curr (Tensor): [B,128,128,128] bev_encoder 输出。
            prev_state64 (Tensor): [B,128,64,64] 上一帧融合后的状态。
            warp_mat (Tensor): [B,3,3] 当前帧 64x64 网格 -> 上一帧 64x64 网格。
            has_prev (Tensor|None): [B] 或 [B,1]，首帧为 0。

        返回：
            shared_out (Tensor): [B,128,128,128] 融合后的共享 BEV 特征；
            fused64 (Tensor): [B,128,64,64] 当前帧融合后的 64x64 状态（缓存给下一帧）。
        """
        cur_state = self.downsample_feat(shared_curr)
        fused_state, delta = self.fuse_state(
            cur_state, prev_state64, warp_mat, has_prev)
        if delta.shape[-2:] != shared_curr.shape[-2:]:
            delta_up = F.interpolate(
                delta,
                size=shared_curr.shape[-2:],
                mode=self.up_mode,
                align_corners=False)
        else:
            delta_up = delta
        return shared_curr + delta_up, fused_state
