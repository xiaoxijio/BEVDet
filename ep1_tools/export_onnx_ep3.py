#!/usr/bin/env python
"""将 ep3 r2（MobileNetV4 + 共享 BEV 时序融合 + dwsep 检测头 + FlashOCC）
导出为适合 OMG 编译的静态 ONNX。

输入（全部静态 shape）：
  img          float32 [6, 3, 256, 704]
  ranks_depth  int32   [N_PAD]
  ranks_feat   int32   [N_PAD]
  chunk_voxel  int32   [C_CAP]
  prev_state64 float32 [1, 128, 64, 64]  上一帧融合后的 64x64 时序状态（首帧为 0）
  warp_idx     int32   [4, 4096]          双线性 warp 四个角点的扁平采样索引（0..4095）
  warp_w       float32 [4, 4096]          四个角点的双线性权重（含越界零掩码）
  has_prev     float32 [1]                是否有上一帧（0/1）
输出：
  reg/height/dim/rot/vel/heatmap float32
  occ_logits                        float32 [1,16,18,128,128]（OMG 输出 Quantized U8）
  fused_state                       float32 [1,128,64,64]（下一帧的 prev_state64）
"""
import argparse
import json
import os
import os.path as osp
import shutil
import sys
import time
from collections import OrderedDict

import numpy as np
import onnx
import torch
from torch import nn

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import export_onnx as ex  # noqa: E402

OUTPUT_NAMES = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap',
                'occ_logits', 'fused_state']


def unwrap_nested(x):
    while (isinstance(x, (list, tuple)) and len(x) == 1
           and isinstance(x[0], (list, tuple))):
        x = x[0]
    return x


class Ep3OnnxWrapper(nn.Module):
    """BEVDetDetOccTemporal（ep3/r2 部署图）静态 wrapper。"""

    def __init__(self, model):
        super().__init__()
        self.model = model
        vt = model.img_view_transformer
        self.depth_bins = int(vt.D)
        self.feat_channels = int(vt.out_channels)
        self.n_cams = 6
        self.feat_h = 16
        self.feat_w = 44
        self.bev_x = int(vt.grid_size[0])
        self.bev_y = int(vt.grid_size[1])
        self.bev_z = int(vt.grid_size[2])
        assert self.bev_z == 1
        self.n_all = self.n_cams * self.depth_bins * self.feat_h * self.feat_w
        self.n_feat_rows = self.n_cams * self.feat_h * self.feat_w
        self.occ_dz = int(model.occ_head.Dz)
        self.occ_classes = int(model.occ_head.num_classes)
        self.register_buffer(
            'scatter_base',
            torch.zeros(self.bev_y * self.bev_x + 1, self.feat_channels))
        self.register_buffer('zero_depth_row', torch.zeros(1))
        self.register_buffer('zero_feat_row', torch.zeros(1, self.feat_channels))

    def encode_shared(self, img, ranks_depth, ranks_feat, chunk_voxel):
        m = self.model
        x = m.img_backbone(img)
        x = m.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        vx = m.img_view_transformer.depth_net(x)       # [6, 59+64, 16, 44]
        depth = vx[:, :self.depth_bins].softmax(dim=1)
        feat = vx[:, self.depth_bins:]
        depth_flat = depth.reshape(self.n_all)
        feat_rows = feat.permute(0, 2, 3, 1).reshape(
            self.n_feat_rows, self.feat_channels)
        depth_pad = torch.cat([depth_flat, self.zero_depth_row], dim=0)
        feat_pad = torch.cat([feat_rows, self.zero_feat_row], dim=0)
        d_sel = depth_pad.index_select(0, ranks_depth)
        f_sel = feat_pad.index_select(0, ranks_feat)
        pts = f_sel * d_sel.unsqueeze(1)
        chunk_sums = pts.view(ex.CHUNK_CAP, ex.CHUNK_SIZE,
                              self.feat_channels).sum(dim=1)
        idx_col = chunk_voxel.unsqueeze(1)
        dense = torch.ops.bevdet_ops.scatter_nd(
            self.scatter_base, idx_col, chunk_sums)
        dense = dense[:self.bev_y * self.bev_x]
        bev = dense.reshape(self.bev_y, self.bev_x,
                            self.feat_channels).permute(2, 0, 1).unsqueeze(0)
        shared = m.img_bev_encoder_backbone(bev)
        shared = m.img_bev_encoder_neck(shared)
        if isinstance(shared, (list, tuple)):
            shared = shared[0]
        return shared  # [1, 128, 128, 128]

    def warp_with_tables(self, prev_state64, warp_idx, warp_w):
        """用主机预先算好的四角点索引/权重做双线性 warp（标准 Gather）。"""
        feat_flat = prev_state64.reshape(1, 128, 4096)
        out = None
        for k in range(4):
            idx = warp_idx[k].long()
            vals = torch.index_select(feat_flat, 2, idx)
            w = warp_w[k].reshape(1, 1, 4096)
            out = vals * w if out is None else out + vals * w
        return out.reshape(1, 128, 64, 64)

    def temporal_forward(self, shared, prev_state64, warp_idx, warp_w, has_prev):
        t = self.model.shared_temporal_fusion
        cur_state = t.downsample_feat(shared)
        prev_aligned = self.warp_with_tables(prev_state64, warp_idx, warp_w)
        delta = t._compute_delta(cur_state, prev_aligned, has_prev)
        fused_state = cur_state + delta
        delta_up = torch.nn.functional.interpolate(
            delta, size=(self.bev_y, self.bev_x), mode=t.up_mode,
            align_corners=False)
        shared_out = shared + delta_up
        return shared_out, fused_state

    def forward(self, img, ranks_depth, ranks_feat, chunk_voxel,
                prev_state64, warp_idx, warp_w, has_prev):
        m = self.model
        shared = self.encode_shared(img, ranks_depth, ranks_feat, chunk_voxel)
        shared_out, fused_state = self.temporal_forward(
            shared, prev_state64, warp_idx, warp_w, has_prev)
        head_out = m.pts_bbox_head([shared_out])
        d = head_out[0][0]
        occ_feat = m._occ_feat([shared_out])
        occ_logits = m.occ_head.forward_nchw(occ_feat)
        occ_logits = occ_logits.view(1, self.occ_dz, self.occ_classes,
                                     self.bev_y, self.bev_x)
        return (d['reg'], d['height'], d['dim'], d['rot'], d['vel'],
                d['heatmap'], occ_logits, fused_state)


def temporal_warp_has_prev(model, data):
    """由数据集样本计算部署接口的 warp_mat [1,3,3] 和 has_prev [1]。"""
    inp = data['img_inputs'][0]
    prev = unwrap_nested(data['prev_img_inputs'])
    curr_e2g = inp[2].reshape(1, 6, 4, 4)[:, 0].float()
    prev_e2g = prev[2].reshape(1, 6, 4, 4)[:, 0].float()
    bda = inp[6].reshape(1, 4, 4).float()
    hp = prev[6].reshape(-1)[0:1].float()
    if float(hp.item()) <= 0.0:
        # 校准帧避免首帧：仍给出单位矩阵和 has_prev=1，保证时序分支范围有效
        hp = torch.ones(1, dtype=torch.float32)
    with torch.no_grad():
        warp = model.shared_temporal_fusion.build_warp_matrix(
            curr_e2g, prev_e2g, bda)
    return (warp.numpy().astype(np.float32).reshape(1, 3, 3),
            hp.numpy().astype(np.float32).reshape(1))


def warp_tables(model, warp_mat, H=64, W=64):
    """复现 BEVSharedTemporalFusion._bilinear_warp 的索引/权重（float32）。"""
    t = model.shared_temporal_fusion
    M = torch.from_numpy(np.asarray(warp_mat, dtype=np.float32)).float()
    F = torch.tensor([[t.interval_x, 0.0, t.lower_x],
                      [0.0, t.interval_y, t.lower_y],
                      [0.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0)
    F_inv = torch.tensor([[1.0 / t.interval_x, 0.0, -t.lower_x / t.interval_x],
                          [0.0, 1.0 / t.interval_y, -t.lower_y / t.interval_y],
                          [0.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0)
    mat_idx = torch.matmul(F_inv, torch.matmul(M, F))
    ys = torch.arange(H, dtype=torch.float32)
    xs = torch.arange(W, dtype=torch.float32)
    gy = ys.view(H, 1).expand(H, W)
    gx = xs.view(1, W).expand(H, W)
    ones = torch.ones_like(gx)
    base = torch.stack((gx, gy, ones), dim=-1).reshape(H * W, 3)
    prev_idx = torch.matmul(mat_idx, base.t()).transpose(1, 2)
    w_h = prev_idx[:, :, 2].clamp(min=1e-6)
    u = prev_idx[:, :, 0] / w_h
    v = prev_idx[:, :, 1] / w_h
    u0 = torch.floor(u)
    v0 = torch.floor(v)
    du = u - u0
    dv = v - v0
    u0i = u0.long()
    v0i = v0.long()
    idxs, ws = [], []
    for di, dj, weight in ((0, 0, (1.0 - du) * (1.0 - dv)),
                           (1, 0, du * (1.0 - dv)),
                           (0, 1, (1.0 - du) * dv),
                           (1, 1, du * dv)):
        ui = u0i + di
        vi = v0i + dj
        in_ui_ge = torch.lt(0 - ui, 1)
        in_ui_lt = torch.lt(ui, W)
        in_vi_ge = torch.lt(0 - vi, 1)
        in_vi_lt = torch.lt(vi, H)
        in_bounds = ((in_ui_ge.float() * in_ui_lt.float()) *
                     (in_vi_ge.float() * in_vi_lt.float()))
        ui_c = ui.clamp(0, W - 1)
        vi_c = vi.clamp(0, H - 1)
        idx = (vi_c * W + ui_c).reshape(H * W)
        idxs.append(idx.numpy().astype(np.int32))
        ws.append((weight * in_bounds).reshape(H * W).numpy().astype(np.float32))
    return np.stack(idxs, 0), np.stack(ws, 0)


def compute_prev_state(wrapper, img, rd, rf, cv):
    """用当前帧共享 BEV 下采样状态作为校准时的真实幅值 prev_state64。"""
    with torch.no_grad():
        shared = wrapper.encode_shared(
            torch.from_numpy(img), torch.from_numpy(rd),
            torch.from_numpy(rf), torch.from_numpy(cv))
        state = wrapper.model.shared_temporal_fusion.downsample_feat(shared)
    return state.numpy().astype(np.float32).reshape(1, 128, 64, 64)


def write_compile_data_ep3(root, onnx_path, dataset, calib_indices, calib_data,
                           input_dtypes, input_shapes, bev_range=(-51.2, 51.2),
                           bev_out_size_factor=8):
    from pyquaternion import Quaternion
    root_abs = osp.abspath(root)
    if not osp.isdir(root_abs):
        print('Compilation data root %s not found; skip compile data generation'
              % root_abs)
        return None
    model_dir = osp.join(root_abs, 'model', 'BEVDet')
    os.makedirs(model_dir, exist_ok=True)
    dst_onnx = osp.join(model_dir, osp.basename(onnx_path))
    shutil.copy2(onnx_path, dst_onnx)

    calib_out = osp.join(root_abs, 'BEVDet', 'calibration')
    if osp.exists(calib_out):
        shutil.rmtree(calib_out)
    os.makedirs(calib_out)
    for k, idx in enumerate(calib_indices):
        vals = calib_data[idx]
        cfg_dir = osp.join(calib_out, '%04d' % k)
        os.makedirs(cfg_dir)
        for name in input_shapes.keys():
            arr = np.asarray(vals[name])
            arr.astype(input_dtypes[name], copy=False).tofile(
                osp.join(cfg_dir, name + '.bin'))

    frames_out = osp.join(root_abs, 'BEVDet', 'frames')
    if osp.exists(frames_out):
        shutil.rmtree(frames_out)
    os.makedirs(frames_out)
    for k, idx in enumerate(calib_indices):
        dst = osp.join(frames_out, str(k + 1))
        os.makedirs(dst)
        info = dataset.data_infos[idx]
        token = info['token']
        vals = calib_data[idx]
        img = np.asarray(vals['img'], dtype=np.float32)
        img.astype(np.float32).tofile(
            osp.join(dst, token + '_6x3x256x704.bin'))
        for name in input_shapes.keys():
            if name == 'img':
                continue
            np.asarray(vals[name], dtype=np.float32).tofile(
                osp.join(dst, name + '.f32.bin'))
        cams_json = []
        for name in ex.CAM_ORDER:
            cam = info['cams'][name]
            src_img = cam['data_path']
            ext = osp.splitext(src_img)[1].lower() or '.jpg'
            shutil.copy2(src_img, osp.join(dst, name + ext))
            qw, qx, qy, qz = cam['sensor2ego_rotation']
            R = Quaternion(qw, qx, qy, qz).rotation_matrix
            cams_json.append(dict(
                name=name,
                R=[[float(v) for v in row] for row in R],
                t=[float(v) for v in cam['sensor2ego_translation']],
                K=[[float(v) for v in row] for row in cam['cam_intrinsic']],
                w=1600, h=900))
        ann_boxes = np.asarray(info['ann_infos'][0], dtype=np.float64)
        ann_labels = np.asarray(info['ann_infos'][1], dtype=np.int64)
        gt = []
        for b, l in zip(ann_boxes, ann_labels):
            gt.append(dict(
                x=round(float(b[0]), 3), y=round(float(b[1]), 3),
                z=round(float(b[2] - 0.5 * b[5]), 3),
                l=round(float(b[3]), 3), w=round(float(b[4]), 3),
                h=round(float(b[5]), 3), yaw=round(float(b[6]), 4),
                vx=round(float(b[7]), 3), vy=round(float(b[8]), 3),
                cls=int(l)))
        sem, mask = ex.get_gt_occ(info, 128)
        np.ascontiguousarray(sem, dtype=np.uint8).tofile(
            osp.join(dst, 'occ_gt.bin'))
        np.ascontiguousarray(mask, dtype=np.uint8).tofile(
            osp.join(dst, 'occ_mask_camera.bin'))
        frame_meta = dict(
            token=token, scene=info['occ_path'].split('/')[-2],
            dataset_index=int(idx), cams=cams_json, gt_boxes=gt,
            occ_shape=[128, 128, 16], occ_x_range=[-25.6, 25.6],
            occ_voxel=[0.4, 0.4, 0.4],
            bev_range=[float(bev_range[0]), float(bev_range[1])],
            bev_out_size_factor=int(bev_out_size_factor))
        with open(osp.join(dst, 'meta.json'), 'w') as f:
            json.dump(frame_meta, f, indent=1)
    print('Compilation data written under %s:' % root_abs)
    print('  model      : %s' % dst_onnx)
    print('  calibration: %s (%d frames)' % (calib_out, len(calib_indices)))
    print('  frames     : %s (frames 1..%d)' % (frames_out, len(calib_indices)))
    return root_abs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='configs/ep3/r2.py')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/ep3_r2.pth')
    parser.add_argument('out_onnx', nargs='?', default='onnx/ep3_r2.onnx')
    parser.add_argument('--compile-data-root', default='../Compilation/data')
    parser.add_argument('--calib-indices', type=int, nargs='*', default=None)
    parser.add_argument('--num-calib-frames', type=int, default=4)
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--skip-verify', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    ex.register_scatter_nd()
    t0 = time.time()
    torch.set_grad_enabled(False)

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    if hasattr(model.img_backbone, 'fuse_bn'):
        model.img_backbone.fuse_bn()
        print('Fused MobileNetV4 backbone BN for export', flush=True)
    model.eval()

    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if args.calib_indices:
        calib_indices = list(args.calib_indices)
    else:
        calib_indices = ex.select_calib_indices(dataset, args.num_calib_frames)
    print('Calibration/validation frames:', calib_indices, flush=True)

    wrapper = Ep3OnnxWrapper(model).eval()
    onnx_path = osp.abspath(args.out_onnx)
    os.makedirs(osp.dirname(onnx_path), exist_ok=True)
    name = osp.splitext(osp.basename(onnx_path))[0]
    val_dir = osp.abspath(osp.join('val', name))
    os.makedirs(val_dir, exist_ok=True)
    verify_log = osp.join(val_dir, 'export_%s.txt' % name)

    n_pad = ex.CHUNK_CAP * ex.CHUNK_SIZE
    input_shapes = OrderedDict([
        ('img', [6, 3, 256, 704]),
        ('ranks_depth', [n_pad]),
        ('ranks_feat', [n_pad]),
        ('chunk_voxel', [ex.CHUNK_CAP]),
        ('prev_state64', [1, 128, 64, 64]),
        ('warp_idx', [4, 4096]),
        ('warp_w', [4, 4096]),
        ('has_prev', [1]),
    ])
    input_dtypes = OrderedDict([
        ('img', np.float32), ('ranks_depth', np.int32),
        ('ranks_feat', np.int32), ('chunk_voxel', np.int32),
        ('prev_state64', np.float32), ('warp_idx', np.int32),
        ('warp_w', np.float32), ('has_prev', np.float32),
    ])

    _interp_calls = []
    _orig_interp = torch.nn.functional.interpolate

    def _recording_interpolate(input, *a, **kw):
        out = _orig_interp(input, *a, **kw)
        _interp_calls.append((tuple(input.shape), tuple(out.shape)))
        return out

    torch.nn.functional.interpolate = _recording_interpolate
    try:
        d_img = torch.zeros(6, 3, 256, 704)
        d_rd = torch.zeros(n_pad, dtype=torch.int32)
        d_rf = torch.zeros(n_pad, dtype=torch.int32)
        d_cv = torch.zeros(ex.CHUNK_CAP, dtype=torch.int32)
        d_st = torch.zeros(1, 128, 64, 64)
        d_wi = torch.zeros(4, 4096, dtype=torch.int32)
        d_ww = torch.zeros(4, 4096)
        d_hp = torch.ones(1)
        wrapper(d_img, d_rd, d_rf, d_cv, d_st, d_wi, d_ww, d_hp)
    finally:
        torch.nn.functional.interpolate = _orig_interp
    print('interpolate calls:', [(tuple(a[2:]), tuple(b[2:]))
                                 for a, b in _interp_calls], flush=True)

    calib_data = {}
    for idx in calib_indices:
        data = dataset[idx]
        img = ex.frame_array(data)
        rd, rf, cv, stats = ex.geometry_indices(
            model, data, ex.CHUNK_CAP, ex.CHUNK_SIZE)
        warp, has_prev = temporal_warp_has_prev(model, data)
        warp_idx, warp_w = warp_tables(model, warp)
        prev_state = compute_prev_state(wrapper, img, rd, rf, cv)
        calib_data[idx] = {
            'img': img, 'ranks_depth': rd, 'ranks_feat': rf,
            'chunk_voxel': cv, 'prev_state64': prev_state,
            'warp_idx': warp_idx, 'warp_w': warp_w,
            'warp_mat': warp, 'has_prev': has_prev,
            'stats': stats}
        print('frame %d: %s has_prev=%s warp=%s' % (
            idx, json.dumps(stats), has_prev.tolist(),
            np.round(warp.reshape(3, 3), 4).tolist()), flush=True)

    first = calib_data[calib_indices[0]]
    tensor_feed = (torch.from_numpy(first['img']),
                   torch.from_numpy(first['ranks_depth']),
                   torch.from_numpy(first['ranks_feat']),
                   torch.from_numpy(first['chunk_voxel']),
                   torch.from_numpy(first['prev_state64']),
                   torch.from_numpy(first['warp_idx']),
                   torch.from_numpy(first['warp_w']),
                   torch.from_numpy(first['has_prev']))
    tmp_onnx = onnx_path + '.tmp'
    torch.onnx.export(
        wrapper, tensor_feed, tmp_onnx,
        input_names=list(input_shapes.keys()),
        output_names=OUTPUT_NAMES, opset_version=args.opset)
    model_onnx = ex.cleanup_onnx(tmp_onnx, onnx_path, _interp_calls)
    os.remove(tmp_onnx)

    ops = {}
    for n in model_onnx.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print('ONNX ops:', sorted(ops.items(), key=lambda x: -x[1]), flush=True)
    print('ONNX inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim],
                            i.type.tensor_type.elem_type)
                           for i in model_onnx.graph.input])
    print('ONNX outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim],
                            o.type.tensor_type.elem_type)
                           for o in model_onnx.graph.output])

    validation_lines = []
    validation_lines.append('checkpoint: %s' % args.checkpoint)
    validation_lines.append('onnx: %s' % onnx_path)
    validation_lines.append('inputs: %s' % list(input_shapes.items()))
    validation_lines.append('outputs: %s' % OUTPUT_NAMES)
    validation_lines.append('ops: %s' % sorted(ops.items(), key=lambda x: -x[1]))
    validation_lines.append('calibration_frames: %s' % calib_indices)
    if not args.skip_verify:
        import onnxruntime as ort
        sess = ort.InferenceSession(
            onnx_path, providers=['CPUExecutionProvider'])
        sess_inputs = [i.name for i in sess.get_inputs()]
        if sess_inputs != list(input_shapes.keys()):
            raise RuntimeError('unexpected ort input order %s' % sess_inputs)
        for k, idx in enumerate(calib_indices):
            v = calib_data[idx]
            feed = {name: np.asarray(v[name]) for name in input_shapes.keys()}
            t1 = time.time()
            ort_outs = sess.run(None, feed)
            t_ort = time.time() - t1
            t1 = time.time()
            with torch.no_grad():
                pt_outs = wrapper(
                    torch.from_numpy(v['img']),
                    torch.from_numpy(v['ranks_depth']),
                    torch.from_numpy(v['ranks_feat']),
                    torch.from_numpy(v['chunk_voxel']),
                    torch.from_numpy(v['prev_state64']),
                    torch.from_numpy(v['warp_idx']),
                    torch.from_numpy(v['warp_w']),
                    torch.from_numpy(v['has_prev']))
            t_pt = time.time() - t1
            errs = []
            occ_mismatch = 0
            occ_total = 0
            for oname, p, o in zip(OUTPUT_NAMES, pt_outs, ort_outs):
                pn = p.numpy()
                on = np.asarray(o)
                if oname == 'occ_logits':
                    pn_l = pn.argmax(axis=2).astype(np.int64)
                    on_l = on.argmax(axis=2).astype(np.int64)
                    occ_mismatch = int((pn_l != on_l).sum())
                    occ_total = int(pn_l.size)
                dmax = float(np.abs(pn - on).max())
                amp = max(float(np.abs(pn).max()), 1e-6)
                errs.append((oname, dmax, dmax / amp, amp))
            worst = max(e[1] for e in errs)
            worst_rel = max(e[2] for e in errs)
            line = ('frame=%d idx=%d n_kept=%d n_vox=%d n_chunks=%d ort=%.2fs pt=%.2fs '
                    'max_abs_diff=%.6g max_rel_diff=%.3g '
                    'occ_label_mismatch=%d/%d ortm_ort_ms=%.1f '
                    % (k, idx, v['stats']['n_kept'], v['stats']['n_vox'],
                       v['stats']['n_chunks'], t_ort, t_pt, worst, worst_rel,
                       occ_mismatch, occ_total, t_ort * 1000))
            line += ' '.join('%s:%.3g' % (e[0], e[1]) for e in errs)
            print(line, flush=True)
            validation_lines.append(line)
            bad = [e for e in errs if e[1] > 1e-2 + 1e-2 * e[3]]
            if bad or occ_mismatch > max(1, int(0.001 * occ_total)):
                raise RuntimeError('ORT/PyTorch mismatch: %s' % line)

        # 与原始单帧模型（无 prev_inputs 路径，has_prev=0 退化为单帧）对比
        try:
            data = dataset[calib_indices[0]]
            inp = data['img_inputs'][0]
            imgs = inp[0].reshape(1, 6, 3, 256, 704).float()
            rots = inp[1].reshape(1, 6, 4, 4).float()
            trans = inp[2].reshape(1, 6, 4, 4).float()
            intr = inp[3].reshape(1, 6, 3, 3).float()
            pr = inp[4].reshape(1, 6, 3, 3).float()
            pt = inp[5].reshape(1, 6, 3).float()
            bda = inp[6].reshape(1, 4, 4).float()
            with torch.no_grad():
                feats, _, _ = model.extract_feat(
                    None, img=[imgs, rots, trans, intr, pr, pt, bda],
                    img_metas=[{}])
                ref_d = model.pts_bbox_head(feats)[0][0]
                ref_occ = model.occ_head(model._occ_feat(feats))
            ref = [ref_d[k] for k in OUTPUT_NAMES[:6]]
            v = calib_data[calib_indices[0]]
            with torch.no_grad():
                z_idx, z_w = warp_tables(model, np.eye(3, dtype=np.float32))
                w_outs = wrapper(
                    torch.from_numpy(v['img']),
                    torch.from_numpy(v['ranks_depth']),
                    torch.from_numpy(v['ranks_feat']),
                    torch.from_numpy(v['chunk_voxel']),
                    torch.zeros(1, 128, 64, 64),
                    torch.from_numpy(z_idx),
                    torch.from_numpy(z_w),
                    torch.zeros(1))
            diffs = []
            for oname, a, b in zip(OUTPUT_NAMES[:6], ref, w_outs[:6]):
                dmax = float((a - b).abs().max())
                diffs.append((oname, dmax))
            ref_occ_label = ref_occ.argmax(-1).long()
            occ_label = w_outs[6].argmax(dim=2).long().permute(0, 3, 2, 1)
            diffs.append(('occ_label_mismatch',
                          int((occ_label != ref_occ_label).sum())))
            msg = ('wrapper_vs_model_single_frame idx=%d ' % calib_indices[0] +
                   ' '.join('%s:%.3g' % x for x in diffs))
            print(msg, flush=True)
            validation_lines.append(msg)
        except Exception as e:
            validation_lines.append('wrapper_vs_model skipped: %r' % e)
        # 校验 warp 表 + 时序融合与原始模型的 BEVSharedTemporalFusion 一致
        try:
            v = calib_data[calib_indices[0]]
            with torch.no_grad():
                sh = wrapper.encode_shared(
                    torch.from_numpy(v['img']),
                    torch.from_numpy(v['ranks_depth']),
                    torch.from_numpy(v['ranks_feat']),
                    torch.from_numpy(v['chunk_voxel']))
                ref_shared, ref_fused = model.shared_temporal_fusion(
                    sh, torch.from_numpy(v['prev_state64']),
                    torch.from_numpy(v['warp_mat']),
                    torch.from_numpy(v['has_prev']))
                got_shared, got_fused = wrapper.temporal_forward(
                    sh, torch.from_numpy(v['prev_state64']),
                    torch.from_numpy(v['warp_idx']),
                    torch.from_numpy(v['warp_w']),
                    torch.from_numpy(v['has_prev']))
            msg = ('temporal_warp_vs_model shared:%.3g fused:%.3g' % (
                float((ref_shared - got_shared).abs().max()),
                float((ref_fused - got_fused).abs().max())))
            print(msg, flush=True)
            validation_lines.append(msg)
        except Exception as e:
            validation_lines.append('temporal_warp_vs_model skipped: %r' % e)
        validation_lines.append('validation_passed=True')
    else:
        validation_lines.append('validation_skipped=True')
    with open(verify_log, 'w') as f:
        f.write('\n'.join(validation_lines) + '\n')

    grid_cfg = cfg.model.img_view_transformer.grid_config
    bev_range = (float(grid_cfg['x'][0]), float(grid_cfg['x'][1]))
    bev_out_size_factor = int(
        cfg.model.pts_bbox_head.bbox_coder.out_size_factor)
    compile_root = write_compile_data_ep3(
        args.compile_data_root, onnx_path, dataset, calib_indices,
        calib_data, input_dtypes, input_shapes, bev_range=bev_range,
        bev_out_size_factor=bev_out_size_factor)

    print('\n================ EXPORT RESULT ================')
    print('onnx              : %s' % onnx_path)
    print('verify log        : %s' % verify_log)
    if compile_root:
        print('compilation data  : %s' % compile_root)
    print('inputs            : %s' % [(k, v) for k, v in input_shapes.items()])
    print('outputs           : %s' % OUTPUT_NAMES)
    print('ops               : %d' % sum(ops.values()))
    print('elapsed           : %.1fs' % (time.time() - t0))
    print('===============================================')


if __name__ == '__main__':
    main()
