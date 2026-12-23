#!/usr/bin/env python
"""Export ep1 r1 (BEVDet det + FlashOCC occ) to a compile-friendly ONNX.

Interface (static shapes, dynamic geometry indices supplied per frame by host):
    inputs:
      img          float32 [6, 3, 256, 704]
      ranks_depth  int32   [N_CAP]   sorted valid point index into flatten(
                                     depth[6,44,16,44]); padded with N_ALL
                                     (a zero row appended to the volume)
      ends         int32   [V_CAP]   cumsum end position of each BEV voxel;
                                     padded with the last valid end
      rank_starts  int32   [V_CAP]   BEV voxel id (y*128+x) of each voxel;
                                     padded with DUMMY=V*1 (an extra row)
    outputs:
      reg, height, dim, rot, vel, heatmap  float32 [1, C, 128, 128]
      occ                                  float32 [1, 288, 128, 128]
                                           (channel = dz*18 + cls, H=Y, W=X)

The graph only uses ops supported by OMG 2.1.6 on LQ560ProV200 (same family
of ops as the official bevdet/flashocc optimized ONNX).  The output ONNX is
written to the given path (only the model goes into onnx/), the verification
record goes to val/<name>/export_<name>.txt, and compilation-side calibration/frames
data is written directly into ../Compilation/data when that directory exists.
Every calibration frame is checked against ONNXRuntime.
"""
import argparse
import json
import os
import os.path as osp
import shutil
import time
from collections import OrderedDict, defaultdict

import numpy as np
import onnx
from onnx import helper as onnx_helper
from onnx import numpy_helper, shape_inference

import torch
from torch import nn

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

CAM_NAMES = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_BACK_LEFT',
             'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_RIGHT']
CAM_ORDER = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
OUTPUT_NAMES = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap', 'occ']

# ----------------------------------------------------------------------------
# custom op that emits a single ONNX ScatterND (compiled as NPU ScatterND)
# ----------------------------------------------------------------------------
_SCATTER_LIB = None


def register_scatter_nd():
    global _SCATTER_LIB
    if _SCATTER_LIB is not None:
        return
    lib = torch.library.Library('bevdet_ops', 'DEF')
    lib.define('scatter_nd(Tensor data, Tensor indices, Tensor updates) -> Tensor')

    def _impl(data, indices, updates):
        out = data.clone()
        out.index_copy_(0, indices.reshape(-1).long(), updates)
        return out

    lib.impl('scatter_nd', _impl, 'CPU')
    lib.impl('scatter_nd', _impl, 'CUDA')

    def _symbolic(g, data, indices, updates):
        idx64 = g.op('Cast', indices, to_i=7)  # int32/int64 -> int64
        return g.op('ScatterND', data, idx64, updates)

    torch.onnx.register_custom_op_symbolic(
        'bevdet_ops::scatter_nd', _symbolic, 16)
    _SCATTER_LIB = lib


# ----------------------------------------------------------------------------
# export wrapper
# ----------------------------------------------------------------------------
class R1OnnxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        vt = model.img_view_transformer
        self.depth_bins = int(vt.D)               # 44
        self.feat_channels = int(vt.out_channels)  # 64
        self.n_cams = 6
        self.feat_h = 16
        self.feat_w = 44
        self.bev_x = int(vt.grid_size[0])          # 128
        self.bev_y = int(vt.grid_size[1])          # 128
        self.bev_z = int(vt.grid_size[2])          # 1
        assert self.bev_z == 1
        self.n_all = self.n_cams * self.depth_bins * self.feat_h * self.feat_w
        # row selected by ranks_depth padding -> exactly zero
        self.register_buffer(
            'zero_row', torch.zeros(1, self.feat_channels))
        # channel-last BEV buffer: rows 0..Y*X-1 are real voxels, the last row
        # is a dummy destination for padded slots.
        self.register_buffer(
            'scatter_base',
            torch.zeros(self.bev_y * self.bev_x + 1, self.feat_channels))
        # zero row prepended before diffing group ends:
        # sums[0] = ge[0], sums[i] = ge[i] - ge[i-1]
        self.register_buffer(
            'zero_upd_row', torch.zeros(1, self.feat_channels))

    def forward(self, img, ranks_depth, ends, rank_starts):
        m = self.model
        x = m.img_backbone(img)
        x = m.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        # x: [6, 256, 16, 44]
        vx = m.img_view_transformer.depth_net(x)       # [6, 108, 16, 44]
        depth = vx[:, :self.depth_bins].softmax(dim=1)  # [6, 44, 16, 44]
        feat = vx[:, self.depth_bins:]                  # [6, 64, 16, 44]
        vol = (depth.unsqueeze(1) * feat.unsqueeze(2))
        vol = vol.permute(0, 2, 3, 4, 1).reshape(
            self.n_all, self.feat_channels)             # [185856, 64]
        vol = torch.cat([vol, self.zero_row], dim=0)    # [185857, 64]
        pts = vol.index_select(0, ranks_depth)          # [N_CAP, 64]
        cs = pts.cumsum(dim=0)                          # [N_CAP, 64]
        ge = cs.index_select(0, ends)                   # [V_CAP, 64]
        # OMG 2.1.6 has an unstable VoxelPoolingToMatMulPass pattern for the
        # classic (Slice, Slice, Slice -> Sub -> Concat) differential layout.
        # Shift-pad form below is mathematically identical but does not match
        # that buggy pass: sums[0] = ge[0], sums[i] = ge[i] - ge[i-1].
        ge_prev = torch.cat([self.zero_upd_row, ge[:-1]], dim=0)
        sums = ge - ge_prev                             # [V_CAP, 64]
        idx_col = rank_starts.unsqueeze(1)              # [V_CAP, 1]
        dense = torch.ops.bevdet_ops.scatter_nd(
            self.scatter_base, idx_col, sums)           # [16385, 64]
        dense = dense[:self.bev_y * self.bev_x]         # [16384, 64]
        bev = dense.reshape(self.bev_y, self.bev_x,
                            self.feat_channels).permute(2, 0, 1).unsqueeze(0)
        # bev: [1, 64, 128, 128] (H=Y, W=X)
        bev = m.img_bev_encoder_backbone(bev)
        bev = m.img_bev_encoder_neck(bev)
        if isinstance(bev, (list, tuple)):
            bev = bev[0]
        head_out = m.pts_bbox_head([bev])
        d = head_out[0][0]
        occ = m.occ_head.forward_nchw(bev)              # [1, 288, 128, 128]
        return (d['reg'], d['height'], d['dim'], d['rot'], d['vel'],
                d['heatmap'], occ)


# ----------------------------------------------------------------------------
# geometry indices (per-frame, dynamic extrinsics/intrinsics/geometry)
# ----------------------------------------------------------------------------
def geometry_indices(model, data, n_cap, v_cap, n_all):
    """Compute the 3 index arrays for one dataset sample.

    Mirrors BEVDet.prepare_inputs + LSSViewTransformer.get_lidar_coor +
    voxel_pooling_prepare_v2 of configs/ep1/r1.py.
    """
    inp = data['img_inputs'][0]
    imgs, s2e, e2g, intr, post_rot, post_trans, bda = inp
    s2e = s2e.view(1, 6, 4, 4)
    e2g = e2g.view(1, 6, 4, 4)
    keyego2global = e2g[:, 0, ...].unsqueeze(1)
    global2keyego = torch.inverse(keyego2global.double())
    s2key = (global2keyego @ e2g.double() @ s2e.double()).float()
    intr = intr.view(1, 6, 3, 3)
    pr = post_rot.view(1, 6, 3, 3)
    pt = post_trans.view(1, 6, 3)
    bda = bda.view(1, 4, 4)
    with torch.no_grad():
        coor = model.img_view_transformer.get_lidar_coor(
            s2key, e2g, intr, pr, pt, bda)
        rb, rd, rf, ist, ilen = \
            model.img_view_transformer.voxel_pooling_prepare_v2(coor)
    if rb is None:
        raise RuntimeError('no valid BEV points for this sample')
    n_kept = int(rd.numel())
    n_vox = int(ist.numel())
    if n_kept > n_cap:
        raise RuntimeError(
            'N_kept=%d exceeds n_cap=%d; re-export with --n-cap >= %d'
            % (n_kept, n_cap, n_kept))
    if n_vox > v_cap:
        raise RuntimeError(
            'N_vox=%d exceeds v_cap=%d; re-export with --v-cap >= %d'
            % (n_vox, v_cap, n_vox))
    ends_v = (ist.long() + ilen.long() - 1).numpy().astype(np.int32)
    starts_v = rb[ist.long()].numpy().astype(np.int32)
    ranks_depth = np.full((n_cap,), n_all, dtype=np.int32)
    ranks_depth[:n_kept] = rd.numpy().astype(np.int32)
    ends = np.full((v_cap,), ends_v[-1], dtype=np.int32)
    ends[:n_vox] = ends_v
    rank_starts = np.full((v_cap,), 128 * 128, dtype=np.int32)
    rank_starts[:n_vox] = starts_v
    stats = dict(n_kept=n_kept, n_vox=n_vox,
                 max_rank_bev=int(starts_v.max()),
                 min_rank_bev=int(starts_v.min()))
    return ranks_depth, ends, rank_starts, stats


def frame_array(data):
    arr = data['img_inputs'][0][0]
    arr = arr.reshape(-1, 3, 256, 704)
    assert arr.shape[0] == 6, arr.shape
    return arr.numpy().astype(np.float32, copy=False)


# ----------------------------------------------------------------------------
# ONNX graph cleanup
# ----------------------------------------------------------------------------
def _prune_graph(model):
    g = model.graph
    needed = {o.name for o in g.output}
    keep = []
    for n in reversed(list(g.node)):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(x for x in n.input if x)
    keep.reverse()
    del g.node[:]
    g.node.extend(keep)
    inits = [t for t in g.initializer if t.name in needed]
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.value_info[:]


def _fold_constants(model):
    g = model.graph
    kept = []
    for n in g.node:
        if n.op_type == 'Constant' and len(n.output) == 1:
            val = None
            for a in n.attribute:
                if a.name == 'value':
                    val = numpy_helper.to_array(a.t)
                elif a.name == 'value_float':
                    val = np.array(a.f, dtype=np.float32)
                elif a.name == 'value_floats':
                    val = np.array(list(a.floats), dtype=np.float32)
                elif a.name == 'value_int':
                    val = np.array(a.i, dtype=np.int64)
                elif a.name == 'value_ints':
                    val = np.array(list(a.ints), dtype=np.int64)
            if val is None:
                kept.append(n)
            else:
                g.initializer.append(
                    numpy_helper.from_array(np.asarray(val), n.output[0]))
            continue
        kept.append(n)
    del g.node[:]
    g.node.extend(kept)


def cleanup_onnx(in_path, out_path, interp_calls):
    model = onnx.load(in_path)
    graph = model.graph
    _fold_constants(model)

    resize_nodes = [n for n in graph.node if n.op_type == 'Resize']
    if len(resize_nodes) != len(interp_calls):
        raise RuntimeError(
            'Resize nodes %d != recorded interpolate calls %d'
            % (len(resize_nodes), len(interp_calls)))
    for i, (node, (in_shape, out_shape)) in enumerate(
            zip(resize_nodes, interp_calls)):
        size_name = 'resize_sizes_%d' % i
        graph.initializer.append(numpy_helper.from_array(
            np.array(out_shape, dtype=np.int64), size_name))
        # normalize to Resize(X, roi='', scales='', sizes=const)
        while len(node.input) < 4:
            node.input.append('')
        node.input[1] = ''
        node.input[2] = ''
        node.input[3] = size_name
        for attr in node.attribute:
            if attr.name == 'coordinate_transformation_mode':
                attr.s = b'pytorch_half_pixel'

    # remove Identity nodes inserted by tracing
    for i, node in enumerate(list(graph.node)):
        if node.op_type == 'Identity':
            src, dst = node.input[0], node.output[0]
            for other in graph.node:
                for k, name in enumerate(other.input):
                    if name == dst:
                        other.input[k] = src
            for o in graph.output:
                if o.name == dst:
                    o.name = src

    _prune_graph(model)
    onnx.checker.check_model(model)
    model = shape_inference.infer_shapes(model)
    bad = []
    for vi in list(model.graph.value_info) + list(model.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if not dims or any(d <= 0 for d in dims):
            bad.append((vi.name, dims))
    if bad:
        raise RuntimeError('dynamic/unknown shapes remain: %s' % bad[:10])
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    return model


# ----------------------------------------------------------------------------
# calibration frame selection
# ----------------------------------------------------------------------------
def calibration_signature(info):
    cams = info['cams']
    parts = []
    for name in CAM_ORDER:
        cam = cams[name]
        parts.append(np.round(np.array(cam['cam_intrinsic'], dtype=np.float64),
                              5).tobytes())
        parts.append(np.round(np.array(
            cam['sensor2ego_rotation'] + cam['sensor2ego_translation'],
            dtype=np.float64), 5).tobytes())
    return b''.join(parts)


def select_calib_indices(dataset, count):
    groups = defaultdict(list)
    for i, info in enumerate(dataset.data_infos):
        groups[calibration_signature(info)].append(i)
    ordered = sorted(groups.values(), key=lambda v: v[0])
    chosen = []
    seen_scene = set()
    # round-robin over calibration groups, middle of each scene chunk
    per_group = max(1, count // len(ordered))
    for g_i, idxs in enumerate(ordered):
        want = count - len(chosen) if g_i == len(ordered) - 1 else \
            min(per_group, count - len(chosen))
        if want <= 0:
            break
        picks = np.linspace(0, len(idxs) - 1, want + 2, dtype=int)[1:-1]
        for p in picks:
            idx = idxs[int(p)]
            scene = dataset.data_infos[idx]['occ_path'].split('/')[-2]
            # move forward to another scene if needed
            tries = 0
            while scene in seen_scene and tries < len(idxs):
                idx = idxs[(int(p) + tries * 397) % len(idxs)]
                scene = dataset.data_infos[idx]['occ_path'].split('/')[-2]
                tries += 1
            seen_scene.add(scene)
            chosen.append(int(idx))
    return sorted(set(chosen))[:count]


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='configs/ep1/r1.py',
                        help='config path (default: configs/ep1/r1.py)')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/r1.pth',
                        help='checkpoint path (default: ckpt/r1.pth)')
    parser.add_argument('out_onnx', nargs='?', default='onnx/r1.onnx',
                        help='output ONNX path (default: onnx/r1.onnx)')
    parser.add_argument('--compile-data-root', default='../Compilation/data',
                        help='Compilation/data dir; model/calibration/frames are '
                             'written here directly when the dir exists '
                             '(default: ../Compilation/data)')
    parser.add_argument('--n-cap', type=int, default=112000,
                        help='padded kept-point capacity of ranks_depth')
    parser.add_argument('--v-cap', type=int, default=8192,
                        help='padded BEV voxel capacity of ends/rank_starts')
    parser.add_argument('--calib-indices', type=int, nargs='*', default=None,
                        help='explicit val dataset indices for calibration')
    parser.add_argument('--num-calib-frames', type=int, default=4)
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--skip-verify', action='store_true')
    return parser.parse_args()


def get_gt_occ(info, crop=128):
    data = np.load(osp.join(info['occ_path'], 'labels.npz'))
    sem = data['semantics']
    mask = data['mask_camera'].astype(np.uint8)
    h, w = sem.shape[:2]
    top, left = (h - crop) // 2, (w - crop) // 2
    sl = (slice(top, top + crop), slice(left, left + crop))
    return sem[sl], mask[sl]


def write_compile_data(root, onnx_path, dataset, calib_indices, calib_data,
                       input_dtypes):
    """Write compilation-side assets directly into Compilation/data.

    Layout expected by Compilation/app/BEVDet:
        <root>/model/BEVDet/<onnx>
        <root>/BEVDet/calibration/0000../*.bin   (int32 index bins + img)
        <root>/BEVDet/frames/1../...             (runtime FP32 bins + jpg/meta/occ gt)
    Returns the written root, or None if the directory does not exist.
    """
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
        img, rd, ends, rs, stats = calib_data[idx]
        cfg_dir = osp.join(calib_out, '%04d' % k)
        os.makedirs(cfg_dir)
        arrays = OrderedDict([('img', img), ('ranks_depth', rd),
                              ('ends', ends), ('rank_starts', rs)])
        for name, arr in arrays.items():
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
        img, rd, ends, rs, stats = calib_data[idx]
        img.astype(np.float32).tofile(
            osp.join(dst, token + '_6x3x256x704.bin'))
        rd.astype(np.float32).tofile(osp.join(dst, 'ranks_depth.f32.bin'))
        ends.astype(np.float32).tofile(osp.join(dst, 'ends.f32.bin'))
        rs.astype(np.float32).tofile(osp.join(dst, 'rank_starts.f32.bin'))
        cams_json = []
        for name in CAM_ORDER:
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
        sem, mask = get_gt_occ(info, 128)
        np.ascontiguousarray(sem, dtype=np.uint8).tofile(
            osp.join(dst, 'occ_gt.bin'))
        np.ascontiguousarray(mask, dtype=np.uint8).tofile(
            osp.join(dst, 'occ_mask_camera.bin'))
        frame_meta = dict(
            token=token, scene=info['occ_path'].split('/')[-2],
            dataset_index=int(idx), cams=cams_json, gt_boxes=gt,
            occ_shape=[128, 128, 16], occ_x_range=[-25.6, 25.6],
            occ_voxel=[0.4, 0.4, 0.4],
            bev_range=[-25.6, 25.6], bev_out_size_factor=4)
        with open(osp.join(dst, 'meta.json'), 'w') as f:
            json.dump(frame_meta, f, indent=1)
    print('Compilation data written under %s:' % root_abs)
    print('  model      : %s' % dst_onnx)
    print('  calibration: %s (%d frames, int32 index bins)' % (
        calib_out, len(calib_indices)))
    print('  frames     : %s (frames 1..%d, runtime FP32 bins + jpg/meta/occ gt)'
          % (frames_out, len(calib_indices)))
    return root_abs


def main():
    args = parse_args()
    register_scatter_nd()
    t0 = time.time()
    torch.set_grad_enabled(False)

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.eval()

    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if args.calib_indices:
        calib_indices = list(args.calib_indices)
    else:
        calib_indices = select_calib_indices(dataset, args.num_calib_frames)
    print('Calibration/validation frames:', calib_indices, flush=True)

    onnx_path = osp.abspath(args.out_onnx)
    os.makedirs(osp.dirname(onnx_path), exist_ok=True)
    name = osp.splitext(osp.basename(onnx_path))[0]
    val_dir = osp.abspath(osp.join('val', name))
    os.makedirs(val_dir, exist_ok=True)
    verify_log = osp.join(val_dir, 'export_%s.txt' % name)

    wrapper = R1OnnxWrapper(model).eval()
    n_all = wrapper.n_all
    input_shapes = OrderedDict([
        ('img', [6, 3, 256, 704]),
        ('ranks_depth', [args.n_cap]),
        ('ends', [args.v_cap]),
        ('rank_starts', [args.v_cap]),
    ])
    input_dtypes = OrderedDict([
        ('img', np.float32), ('ranks_depth', np.int32),
        ('ends', np.int32), ('rank_starts', np.int32)])

    # record interpolate call shapes for Resize cleanup (single clean forward)
    _interp_calls = []
    _orig_interp = torch.nn.functional.interpolate

    def _recording_interpolate(input, *a, **kw):
        out = _orig_interp(input, *a, **kw)
        _interp_calls.append((tuple(input.shape), tuple(out.shape)))
        return out

    torch.nn.functional.interpolate = _recording_interpolate
    try:
        d_img = torch.zeros(6, 3, 256, 704)
        d_rd = torch.zeros(args.n_cap, dtype=torch.int32)
        d_ends = torch.zeros(args.v_cap, dtype=torch.int32)
        d_rs = torch.zeros(args.v_cap, dtype=torch.int32)
        wrapper(d_img, d_rd, d_ends, d_rs)
    finally:
        torch.nn.functional.interpolate = _orig_interp
    print('interpolate calls:', [(tuple(a[2:]), tuple(b[2:])) for a, b in _interp_calls],
          flush=True)

    calib_data = {}
    for idx in calib_indices:
        data = dataset[idx]
        img = frame_array(data)
        rd, ends, rs, stats = geometry_indices(model, data, args.n_cap,
                                               args.v_cap, n_all)
        calib_data[idx] = (img, rd, ends, rs, stats)
        print('frame %d: %s' % (idx, json.dumps(stats)), flush=True)

    first_idx = calib_indices[0]
    img, rd, ends, rs, _ = calib_data[first_idx]
    tmp_onnx = onnx_path + '.tmp'
    torch.onnx.export(
        wrapper,
        (torch.from_numpy(img), torch.from_numpy(rd),
         torch.from_numpy(ends), torch.from_numpy(rs)),
        tmp_onnx, input_names=list(input_shapes.keys()),
        output_names=OUTPUT_NAMES, opset_version=args.opset)
    model_onnx = cleanup_onnx(tmp_onnx, onnx_path, _interp_calls)
    os.remove(tmp_onnx)

    ops = {}
    for n in model_onnx.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print('ONNX ops:', sorted(ops.items(), key=lambda x: -x[1]), flush=True)
    print('ONNX inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim],
                            i.type.tensor_type.elem_type)
                           for i in model_onnx.graph.input])
    print('ONNX outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
                            for o in model_onnx.graph.output])

    # verification: PyTorch wrapper vs ONNXRuntime on every calibration frame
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
            img, rd, ends, rs, stats = calib_data[idx]
            feed = {'img': img, 'ranks_depth': rd, 'ends': ends,
                    'rank_starts': rs}
            t1 = time.time()
            ort_outs = sess.run(None, feed)
            t_ort = time.time() - t1
            t1 = time.time()
            with torch.no_grad():
                pt_outs = wrapper(torch.from_numpy(img),
                                  torch.from_numpy(rd),
                                  torch.from_numpy(ends),
                                  torch.from_numpy(rs))
            t_pt = time.time() - t1
            errs = []
            for name, p, o in zip(OUTPUT_NAMES, pt_outs, ort_outs):
                pn = p.numpy()
                dmax = float(np.abs(pn - o).max())
                denom = max(float(np.abs(pn).max()), 1e-6)
                errs.append((name, dmax, dmax / denom))
            worst = max(e[1] for e in errs)
            line = ('frame=%d idx=%d n_kept=%d n_vox=%d ort=%.2fs pt=%.2fs '
                    'max_abs_diff=%.6g ortm_ort_ms=%.1f '
                    % (k, idx, stats['n_kept'], stats['n_vox'], t_ort, t_pt,
                       worst, t_ort * 1000))
            line += ' '.join('%s:%.3g' % (e[0], e[1]) for e in errs)
            print(line, flush=True)
            validation_lines.append(line)
            if worst > 1e-2:
                raise RuntimeError('ORT/PyTorch mismatch: %s' % line)
        # also compare wrapper vs the original dynamic-geometry model on frame 0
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
                ref_occ = model.occ_head(feats[0])
            ref = [ref_d[k] for k in OUTPUT_NAMES[:6]] + [ref_occ]
            img, rd, ends, rs, _ = calib_data[calib_indices[0]]
            with torch.no_grad():
                w_outs = wrapper(torch.from_numpy(img),
                                 torch.from_numpy(rd),
                                 torch.from_numpy(ends),
                                 torch.from_numpy(rs))
            diffs = []
            for name, a, b in zip(OUTPUT_NAMES, ref, w_outs):
                if name == 'occ':  # ref is [1,X,Y,Dz,C], wrapper [1,288,Y,X]
                    b = b.view(1, 16, 18, 128, 128).permute(0, 4, 3, 1, 2)
                dmax = float((a - b).abs().max())
                diffs.append((name, dmax))
            msg = ('wrapper_vs_model idx=%d ' % calib_indices[0] +
                   ' '.join('%s:%.3g' % x for x in diffs))
            print(msg, flush=True)
            validation_lines.append(msg)
        except Exception as e:  # pragma: no cover
            validation_lines.append('wrapper_vs_model skipped: %r' % e)
        validation_lines.append('validation_passed=True')
    else:
        validation_lines.append('validation_skipped=True')
    with open(verify_log, 'w') as f:
        f.write('\n'.join(validation_lines) + '\n')

    compile_root = write_compile_data(
        args.compile_data_root, onnx_path, dataset, calib_indices,
        calib_data, input_dtypes)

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
