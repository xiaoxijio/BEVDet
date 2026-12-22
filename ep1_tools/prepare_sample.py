#!/usr/bin/env python
"""Build a small runtime sample dataset for Compilation/app/BEVDet from onnx/r1.

For each calibration frame (selected by export_onnx.py) this writes:
    frames/<1..N>/
        CAM_*.jpg                 original 6 camera images (for visualization)
        <token>_6x3x256x704.bin   model input (float32, NCHW)
        ranks_depth.f32.bin       runtime FP32 copies of the 3 index inputs
        ends.f32.bin              (ORTM inputs are always FP32)
        rank_starts.f32.bin
        meta.json                 calibration, GT boxes (ego frame, bottom z),
                                  occ grid info
        occ_gt.bin                uint8 [128,128,16] = (X,Y,Z), center crop
        occ_mask_camera.bin       uint8 [128,128,16]
The ONNX/ORTM calibration bins (int32) come from onnx/r1/calibration/*.
"""
import argparse
import json
import os
import os.path as osp
import pickle
import shutil

import numpy as np
from pyquaternion import Quaternion


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ep1/r1.py')
    parser.add_argument('--onnx-dir', default='onnx/r1')
    parser.add_argument('--out', default='/tmp/BEVDet_sample')
    return parser.parse_args()


def main():
    args = parse_args()
    onnx_dir = osp.abspath(args.onnx_dir)
    meta = json.load(open(osp.join(onnx_dir, 'export_meta.json')))
    frames = meta['calibration_frames']
    # read val infos directly (no mmdet3d import needed)
    import pickle
    infos = pickle.load(open(
        'data/nuscenes/bevdetv3-nuscenes_infos_val.pkl', 'rb'))['infos']
    cams_order = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                  'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
    out_root = osp.abspath(args.out)
    os.makedirs(osp.join(out_root, 'frames'), exist_ok=True)
    for k, fm in enumerate(frames):
        idx = int(fm['dataset_index'])
        info = infos[idx]
        token = info['token']
        run_src = osp.join(onnx_dir, 'runtime', '%04d' % k)
        dst = osp.join(out_root, 'frames', str(k + 1))
        os.makedirs(dst, exist_ok=True)
        # model input & index inputs (runtime FP32)
        shutil.copy2(osp.join(run_src, 'img.f32.bin'),
                     osp.join(dst, token + '_6x3x256x704.bin'))
        for name in ['ranks_depth', 'ends', 'rank_starts']:
            shutil.copy2(osp.join(run_src, name + '.f32.bin'),
                         osp.join(dst, name + '.f32.bin'))
        # camera jpgs + calibration
        cams_json = []
        for name in cams_order:
            cam = info['cams'][name]
            src_img = cam['data_path']
            ext = osp.splitext(src_img)[1] or '.jpg'
            shutil.copy2(src_img, osp.join(dst, name + ext.lower()))
            qw, qx, qy, qz = cam['sensor2ego_rotation']
            R = Quaternion(qw, qx, qy, qz).rotation_matrix
            cams_json.append(dict(
                name=name,
                R=[[float(v) for v in row] for row in R],
                t=[float(v) for v in cam['sensor2ego_translation']],
                K=[[float(v) for v in row] for row in cam['cam_intrinsic']],
                w=1600, h=900))
        # GT boxes: ann_infos are ego frame center z (l,w,h) -> convert to
        # bottom z to match mmdet3d LiDAR boxes used by prediction outputs.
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
        # occ GT: center crop 128x128x16 (X,Y,Z)
        occ = np.load(osp.join(info['occ_path'], 'labels.npz'))
        sem = occ['semantics']
        mask = occ['mask_camera'].astype(np.uint8)
        h, w = sem.shape[:2]
        top, left = (h - 128) // 2, (w - 128) // 2
        sl = (slice(top, top + 128), slice(left, left + 128))
        np.ascontiguousarray(sem[sl], dtype=np.uint8).tofile(
            osp.join(dst, 'occ_gt.bin'))
        np.ascontiguousarray(mask[sl], dtype=np.uint8).tofile(
            osp.join(dst, 'occ_mask_camera.bin'))
        frame_meta = dict(
            token=token, scene=fm['scene'], dataset_index=idx,
            cams=cams_json, gt_boxes=gt,
            occ_shape=[128, 128, 16], occ_x_range=[-25.6, 25.6],
            occ_voxel=[0.4, 0.4, 0.4],
            bev_range=[-25.6, 25.6], bev_out_size_factor=4,
            check_order=['1', '2', '3', '4'],
        )
        with open(osp.join(dst, 'meta.json'), 'w') as f:
            json.dump(frame_meta, f, indent=1)
        print('frame %d -> %s (token %s, %d GT)' % (
            k + 1, dst, token, len(gt)))
    print('Sample dataset written to', out_root)


if __name__ == '__main__':
    main()
