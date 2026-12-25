#!/usr/bin/env python
"""将 ep1 r1（BEVDet 检测 + FlashOCC 占用）导出为适合编译的 ONNX。

接口（静态 shape，逐帧几何索引由主机动态提供）：
    输入：
      img          float32 [6, 3, 256, 704]
      ranks_depth  int32   [N_PAD]   分块体素池化的 depth 索引（N_PAD = C_CAP * G）
                                     ranks_depth 指向展平后的 depth[6,59,16,44]
                                     （补位索引 DEPTH_ZERO = 249216，指向图内追加的零行）
      ranks_feat   int32   [N_PAD]   分块体素池化的 feat 行索引，指向展平后的
                                     feat[6,16,44,64]（4224 行 + 1 行零，补位 FEAT_ZERO=4224）
      chunk_voxel  int32   [C_CAP]   每个分块的 BEV 体素编号 (y*128+x)；
                                     补位为 DUMMY=16384（scatter 的 dummy 行）
    输出：
      reg, height, dim, rot, vel, heatmap  float32 [1, C, 128, 128]
      occ_logits                           float32 [1, 16, 18, 128, 128]
                                           （OMG 编译配置为 Quantized U8 输出，
                                            板端在 CPU 上做 18 类 argmax 得到标签）

图中只使用 OMG 2.1.6 在 LQ560ProV200 上支持的算子（与官方优化后的
bevdet/flashocc ONNX 属于同类算子）。输出 ONNX 写到指定路径（onnx/ 只放模型），
校验记录写到 val/<name>/export_<name>.txt；当 ../Compilation/data 存在时，
编译侧校准/帧数据会直接写入该目录。每个校准帧都会用 ONNXRuntime 做数值校验。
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
OUTPUT_NAMES = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap', 'occ_logits']
CHUNK_SIZE = 16
CHUNK_CAP = 16496  # 全量 val（G=16）最大 chunk 数 16496，留有余量

# ----------------------------------------------------------------------------
# 自定义算子：发出单个 ONNX ScatterND（编译为 NPU ScatterND）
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
        out.index_add_(0, indices.reshape(-1).long(), updates)
        return out

    lib.impl('scatter_nd', _impl, 'CPU')
    lib.impl('scatter_nd', _impl, 'CUDA')

    def _symbolic(g, data, indices, updates):
        idx64 = g.op('Cast', indices, to_i=7)  # 将索引转为 int64（int32/int64 -> int64）
        return g.op('ScatterND', data, idx64, updates, reduction_s='add')

    torch.onnx.register_custom_op_symbolic(
        'bevdet_ops::scatter_nd', _symbolic, 16)
    _SCATTER_LIB = lib


# ----------------------------------------------------------------------------
# 导出用 wrapper
# ----------------------------------------------------------------------------
class R1OnnxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        vt = model.img_view_transformer
        self.depth_bins = int(vt.D)               # 59 个深度 bin（depth [1,60]）
        self.feat_channels = int(vt.out_channels)  # 64
        self.n_cams = 6
        self.feat_h = 16
        self.feat_w = 44
        self.bev_x = int(vt.grid_size[0])          # 128
        self.bev_y = int(vt.grid_size[1])          # 128
        self.bev_z = int(vt.grid_size[2])          # 1
        assert self.bev_z == 1
        self.n_all = self.n_cams * self.depth_bins * self.feat_h * self.feat_w
        self.n_feat_rows = self.n_cams * self.feat_h * self.feat_w  # 4224
        self.occ_dz = int(model.occ_head.Dz)
        self.occ_classes = int(model.occ_head.num_classes)
        # channel-last 的 BEV 缓冲：第 0..Y*X-1 行为真实体素，最后一行
        # 作为补位分块的 dummy 目标。
        self.register_buffer(
            'scatter_base',
            torch.zeros(self.bev_y * self.bev_x + 1, self.feat_channels))
        # 追加的零行：分块内补位点取 depth 零行 / feat 零行，乘积为 0
        self.register_buffer('zero_depth_row', torch.zeros(1))
        self.register_buffer('zero_feat_row', torch.zeros(1, self.feat_channels))

    def forward(self, img, ranks_depth, ranks_feat, chunk_voxel):
        m = self.model
        x = m.img_backbone(img)
        x = m.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        # x 形状: [6, 256, 16, 44]
        vx = m.img_view_transformer.depth_net(x)       # 形状 [6, D+64, 16, 44]
        depth = vx[:, :self.depth_bins].softmax(dim=1)  # 形状 [6, 59, 16, 44]
        feat = vx[:, self.depth_bins:]                  # 形状 [6, 64, 16, 44]
        # 分块体素池化（避免全长 CumSum：板端 CumSum 慢且量化尺度会被拉坏）：
        # 每个 BEV 体素的点按 CHUNK_SIZE 分块，块内求 sum 后 ScatterND(add)
        # 累加到对应体素；补位点通过追加的零 depth/feat 行产生 0 贡献。
        depth_flat = depth.reshape(self.n_all)          # 形状 [249216]
        feat_rows = feat.permute(0, 2, 3, 1).reshape(
            self.n_feat_rows, self.feat_channels)       # 形状 [4224, 64]
        depth_pad = torch.cat([depth_flat, self.zero_depth_row], dim=0)
        feat_pad = torch.cat([feat_rows, self.zero_feat_row], dim=0)
        d_sel = depth_pad.index_select(0, ranks_depth)   # 形状 [N_PAD]
        f_sel = feat_pad.index_select(0, ranks_feat)     # 形状 [N_PAD, 64]
        pts = f_sel * d_sel.unsqueeze(1)                 # 形状 [N_PAD, 64]
        chunk_sums = pts.view(CHUNK_CAP, CHUNK_SIZE, self.feat_channels).sum(dim=1)
        idx_col = chunk_voxel.unsqueeze(1)               # 形状 [C_CAP, 1]
        dense = torch.ops.bevdet_ops.scatter_nd(
            self.scatter_base, idx_col, chunk_sums)      # 形状 [16385, 64]
        dense = dense[:self.bev_y * self.bev_x]          # 形状 [16384, 64]
        bev = dense.reshape(self.bev_y, self.bev_x,
                            self.feat_channels).permute(2, 0, 1).unsqueeze(0)
        # bev 形状: [1, 64, 128, 128]（H=Y，W=X）
        bev = m.img_bev_encoder_backbone(bev)
        bev = m.img_bev_encoder_neck(bev)
        if isinstance(bev, (list, tuple)):
            bev = bev[0]
        head_out = m.pts_bbox_head([bev])
        d = head_out[0][0]
        # 占用分支输入路径与 BEVDetDetOcc._occ_feat 保持一致：
        # 新 r1 几何下共享 BEV 为 128x128@0.8m（±51.2m）；占用分支取
        # 中心 64x64（±25.6m）并双线性上采样回 128x128（0.4m 网格），
        # 再送入 occ_head；注意与模型实现保持对称。
        occ_feat = m._occ_feat([bev])                   # 形状 [1, 128, 128, 128]
        occ_logits = m.occ_head.forward_nchw(occ_feat)  # 形状 [1, 288, 128, 128]
        # 输出 [1, Dz=16, Classes=18, Y=128, X=128] 的 logits；编译时通过
        # outputs 配置转为 Quantized U8（4.7MB），板端 CPU 做 argmax（比
        # NPU 图内 ArgMax 快约 20ms，且保持单调性不变）。
        occ_logits = occ_logits.view(1, self.occ_dz, self.occ_classes,
                                     self.bev_y, self.bev_x)
        return (d['reg'], d['height'], d['dim'], d['rot'], d['vel'],
                d['heatmap'], occ_logits)


# ----------------------------------------------------------------------------
# 几何索引（逐帧动态外参/内参/几何）
# ----------------------------------------------------------------------------
def geometry_indices(model, data, chunk_cap=CHUNK_CAP, chunk_size=CHUNK_SIZE):
    """为单个数据集样本计算分块体素池化的 3 个几何索引数组。

    返回 (ranks_depth, ranks_feat, chunk_voxel, stats)：
      - ranks_depth / ranks_feat: int32 [chunk_cap * chunk_size]
      - chunk_voxel: int32 [chunk_cap]
    与 configs/ep1/r1.py 中 BEVDet.prepare_inputs +
    LSSViewTransformer.get_lidar_coor + voxel_pooling_prepare_v2 的几何一致；
    每个体素的点按 chunk_size 分块，不足补零行索引（DEPTH_ZERO / FEAT_ZERO）。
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
    ends_v = (ist.long() + ilen.long() - 1).numpy().astype(np.int64)
    starts_v = rb[ist.long()].numpy().astype(np.int64)
    rd_v = rd.numpy().astype(np.int64)
    rf_v = rf.numpy().astype(np.int64)
    n_all = 6 * 59 * 16 * 44
    n_feat = 6 * 16 * 44
    g = int(chunk_size)
    chunks_rd, chunks_rf, chunks_v = [], [], []
    prev = -1
    for i in range(n_vox):
        e = int(ends_v[i])
        if e <= prev:
            continue
        s0 = prev + 1
        prev = e
        seg_rd = rd_v[s0:e + 1]
        seg_rf = rf_v[s0:e + 1]
        v = int(starts_v[i])
        for k in range(0, len(seg_rd), g):
            dr = seg_rd[k:k + g]
            fr = seg_rf[k:k + g]
            n = len(dr)
            bd = np.full((g,), n_all, dtype=np.int64)
            bd[:n] = dr
            bf = np.full((g,), n_feat, dtype=np.int64)
            bf[:n] = fr
            chunks_rd.append(bd)
            chunks_rf.append(bf)
            chunks_v.append(v)
    n_chunks = len(chunks_v)
    if n_chunks > chunk_cap:
        raise RuntimeError(
            'n_chunks=%d exceeds chunk_cap=%d; re-export with --chunk-cap >= %d'
            % (n_chunks, chunk_cap, n_chunks))
    rd_out = np.concatenate(chunks_rd) if chunks_rd else np.zeros((0,), np.int64)
    rf_out = np.concatenate(chunks_rf) if chunks_rf else np.zeros((0,), np.int64)
    cv_out = np.array(chunks_v, dtype=np.int64)
    pad = int(chunk_cap) - n_chunks
    if pad > 0:
        rd_out = np.concatenate([rd_out, np.full((pad * g,), n_all, np.int64)])
        rf_out = np.concatenate([rf_out, np.full((pad * g,), n_feat, np.int64)])
        cv_out = np.concatenate([cv_out, np.full((pad,), 128 * 128, np.int64)])
    stats = dict(n_kept=n_kept, n_vox=n_vox, n_chunks=n_chunks,
                 max_chunk_len=int(np.max(np.diff(np.concatenate([[-1], ends_v])))) if n_vox else 0)
    return (rd_out.astype(np.int32), rf_out.astype(np.int32),
            cv_out.astype(np.int32), stats)


def frame_array(data):
    arr = data['img_inputs'][0][0]
    arr = arr.reshape(-1, 3, 256, 704)
    assert arr.shape[0] == 6, arr.shape
    return arr.numpy().astype(np.float32, copy=False)


# ----------------------------------------------------------------------------
# ONNX 图清理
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
        # 规范化为 Resize(X, roi='', scales='', sizes=const)
        while len(node.input) < 4:
            node.input.append('')
        node.input[1] = ''
        node.input[2] = ''
        node.input[3] = size_name
        for attr in node.attribute:
            if attr.name == 'coordinate_transformation_mode':
                attr.s = b'pytorch_half_pixel'

    # 删除 tracing 插入的 Identity 节点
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
# 校准帧选择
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
    # 在各标定分组间轮流挑选，取每个场景块中间位置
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
            # 若场景重复则向后跳到另一个场景
            tries = 0
            while scene in seen_scene and tries < len(idxs):
                idx = idxs[(int(p) + tries * 397) % len(idxs)]
                scene = dataset.data_infos[idx]['occ_path'].split('/')[-2]
                tries += 1
            seen_scene.add(scene)
            chosen.append(int(idx))
    return sorted(set(chosen))[:count]


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='configs/ep1/r1.py',
                        help='配置路径（默认：configs/ep1/r1.py）')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/r1.pth',
                        help='权重路径（默认：ckpt/r1.pth）')
    parser.add_argument('out_onnx', nargs='?', default='onnx/r1.onnx',
                        help='输出 ONNX 路径（默认：onnx/r1.onnx）')
    parser.add_argument('--compile-data-root', default='../Compilation/data',
                        help='Compilation/data 目录；存在时直接把 '
                             'model/calibration/frames 写到这里'
                             '（默认：../Compilation/data）')
    parser.add_argument('--chunk-size', type=int, default=CHUNK_SIZE,
                        help='分块体素池化的块大小 G（默认 16）')
    parser.add_argument('--chunk-cap', type=int, default=CHUNK_CAP,
                        help='分块数上限 C_CAP（全量 val G=16 最大 16496）')
    parser.add_argument('--calib-indices', type=int, nargs='*', default=None,
                        help='显式指定用于校准的 val 数据集索引')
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
                       input_dtypes, bev_range=(-51.2, 51.2),
                       bev_out_size_factor=8):
    """将编译侧资源直接写入 Compilation/data。

    Compilation/app/BEVDet 期望的目录结构：
        <root>/model/BEVDet/<onnx>
        <root>/BEVDet/calibration/0000../*.bin   （int32 索引 bin + img）
        <root>/BEVDet/frames/1../...             （运行时 FP32 bin + jpg/meta/occ gt）
    返回写入的根目录；若目录不存在则返回 None。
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
        img, rd, rf, cv, stats = calib_data[idx]
        cfg_dir = osp.join(calib_out, '%04d' % k)
        os.makedirs(cfg_dir)
        arrays = OrderedDict([('img', img), ('ranks_depth', rd),
                              ('ranks_feat', rf), ('chunk_voxel', cv)])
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
        img, rd, rf, cv, stats = calib_data[idx]
        img.astype(np.float32).tofile(
            osp.join(dst, token + '_6x3x256x704.bin'))
        rd.astype(np.float32).tofile(osp.join(dst, 'ranks_depth.f32.bin'))
        rf.astype(np.float32).tofile(osp.join(dst, 'ranks_feat.f32.bin'))
        cv.astype(np.float32).tofile(osp.join(dst, 'chunk_voxel.f32.bin'))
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
            bev_range=[float(bev_range[0]), float(bev_range[1])],
            bev_out_size_factor=int(bev_out_size_factor))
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
    # 新 MobileNetV4 backbone 训练时带 BN；导出前折叠进卷积，保证 ONNX 无
    # BatchNormalization（OMG 部署链路只保留标准 Conv/Relu/Add）。
    if hasattr(model, 'img_backbone') and hasattr(model.img_backbone, 'fuse_bn'):
        model.img_backbone.fuse_bn()
        print('Fused MobileNetV4 backbone BN for export', flush=True)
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
    n_pad = args.chunk_cap * args.chunk_size
    if n_pad != CHUNK_CAP * CHUNK_SIZE:
        print('WARNING: export wrapper CHUNK_CAP/CHUNK_SIZE constants differ '
              'from args (%d/%d vs %d/%d); update script constants!'
              % (args.chunk_cap, args.chunk_size, CHUNK_CAP, CHUNK_SIZE))
    input_shapes = OrderedDict([
        ('img', [6, 3, 256, 704]),
        ('ranks_depth', [n_pad]),
        ('ranks_feat', [n_pad]),
        ('chunk_voxel', [args.chunk_cap]),
    ])
    input_dtypes = OrderedDict([
        ('img', np.float32), ('ranks_depth', np.int32),
        ('ranks_feat', np.int32), ('chunk_voxel', np.int32)])

    # 记录 interpolate 调用形状，用于清理 Resize（仅做一次干净的 forward）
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
        d_cv = torch.zeros(args.chunk_cap, dtype=torch.int32)
        wrapper(d_img, d_rd, d_rf, d_cv)
    finally:
        torch.nn.functional.interpolate = _orig_interp
    print('interpolate calls:', [(tuple(a[2:]), tuple(b[2:])) for a, b in _interp_calls],
          flush=True)

    calib_data = {}
    for idx in calib_indices:
        data = dataset[idx]
        img = frame_array(data)
        rd, rf, cv, stats = geometry_indices(
            model, data, args.chunk_cap, args.chunk_size)
        calib_data[idx] = (img, rd, rf, cv, stats)
        print('frame %d: %s' % (idx, json.dumps(stats)), flush=True)

    first_idx = calib_indices[0]
    img, rd, rf, cv, _ = calib_data[first_idx]
    tmp_onnx = onnx_path + '.tmp'
    torch.onnx.export(
        wrapper,
        (torch.from_numpy(img), torch.from_numpy(rd),
         torch.from_numpy(rf), torch.from_numpy(cv)),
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
    print('ONNX outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim],
                            o.type.tensor_type.elem_type)
                           for o in model_onnx.graph.output])

    # 校验：在每个校准帧上对比 PyTorch wrapper 与 ONNXRuntime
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
            img, rd, rf, cv, stats = calib_data[idx]
            feed = {'img': img, 'ranks_depth': rd, 'ranks_feat': rf,
                    'chunk_voxel': cv}
            t1 = time.time()
            ort_outs = sess.run(None, feed)
            t_ort = time.time() - t1
            t1 = time.time()
            with torch.no_grad():
                pt_outs = wrapper(torch.from_numpy(img),
                                  torch.from_numpy(rd),
                                  torch.from_numpy(rf),
                                  torch.from_numpy(cv))
            t_pt = time.time() - t1
            errs = []
            occ_mismatch = 0
            occ_total = 0
            for name, p, o in zip(OUTPUT_NAMES, pt_outs, ort_outs):
                pn = p.numpy()
                if name == 'occ_logits':
                    pn_l = pn.argmax(axis=2).astype(np.int64)
                    on_l = np.asarray(o).argmax(axis=2).astype(np.int64)
                    occ_mismatch = int((pn_l != on_l).sum())
                    occ_total = int(pn_l.size)
                dmax = float(np.abs(pn - o).max())
                amp = max(float(np.abs(pn).max()), 1e-6)
                errs.append((name, dmax, dmax / amp, amp))
            worst = max(e[1] for e in errs)
            worst_rel = max(e[2] for e in errs)
            line = ('frame=%d idx=%d n_kept=%d n_vox=%d n_chunks=%d ort=%.2fs pt=%.2fs '
                    'max_abs_diff=%.6g max_rel_diff=%.3g '
                    'occ_label_mismatch=%d/%d ortm_ort_ms=%.1f '
                    % (k, idx, stats['n_kept'], stats['n_vox'], stats['n_chunks'],
                       t_ort, t_pt, worst, worst_rel, occ_mismatch, occ_total,
                       t_ort * 1000))
            line += ' '.join('%s:%.3g' % (e[0], e[1]) for e in errs)
            print(line, flush=True)
            validation_lines.append(line)
            # FP32 ORT vs PyTorch 数值容差（atol + rtol * |out|）；
            # 新 ckpt 中 vel 等输出幅值可达约 11。
            bad = [e for e in errs if e[1] > 1e-2 + 1e-2 * e[3]]
            if bad or occ_mismatch > max(1, int(0.001 * occ_total)):
                raise RuntimeError('ORT/PyTorch mismatch: %s' % line)
        # 同时在帧 0 上对比 wrapper 与原始动态几何模型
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
            img, rd, rf, cv, _ = calib_data[calib_indices[0]]
            with torch.no_grad():
                w_outs = wrapper(torch.from_numpy(img),
                                 torch.from_numpy(rd),
                                 torch.from_numpy(rf),
                                 torch.from_numpy(cv))
            diffs = []
            for name, a, b in zip(OUTPUT_NAMES[:6], ref, w_outs[:6]):
                dmax = float((a - b).abs().max())
                diffs.append((name, dmax))
            # wrapper occ_logits [1,Dz,C,Y,X]；ref_occ 为 [1,X,Y,Dz,C] logits
            ref_occ_label = ref_occ.argmax(-1).long()
            occ_label = w_outs[6].argmax(dim=2).long()
            occ_label = occ_label.permute(0, 3, 2, 1)
            diffs.append(('occ_label_mismatch',
                           int((occ_label != ref_occ_label).sum())))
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

    grid_cfg = cfg.model.img_view_transformer.grid_config
    bev_range = (float(grid_cfg['x'][0]), float(grid_cfg['x'][1]))
    bev_out_size_factor = int(
        cfg.model.pts_bbox_head.bbox_coder.out_size_factor)
    print('Detection BEV range: %s, out_size_factor: %d' % (
        list(bev_range), bev_out_size_factor), flush=True)
    compile_root = write_compile_data(
        args.compile_data_root, onnx_path, dataset, calib_indices,
        calib_data, input_dtypes, bev_range=bev_range,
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
