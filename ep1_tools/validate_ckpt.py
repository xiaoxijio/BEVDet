#!/usr/bin/env python
"""Validate the ep1 BEVDet(det) + FlashOCC(occ) checkpoint on nuScenes val.

Typical usage (only config / checkpoint / output dir are needed):
    python ep1_tools/validate_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/

Outputs (all under <out_dir>; default is val/<checkpoint name>/):
    <out_dir>/validate_<name>.json   result summary: mAP / NDS / occ_mIoU first
    <out_dir>/validate_<name>.log    full log, starting with the result block
    <out_dir>/bbox/                  official nuScenes detection eval outputs

Both detection (official nuScenes protocol) and occupancy (18-class mIoU,
mask_camera=True, center-cropped 128^3 GT) are always evaluated together.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.datasets.occ_metrics import Metric_mIoU
from mmdet3d.models import build_model


class Tee(object):
    def __init__(self, stream):
        self.stream = stream
        self.buf = []

    def write(self, s):
        self.stream.write(s)
        self.buf.append(s)
        return len(s)

    def flush(self):
        self.stream.flush()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='configs/ep1/r1.py',
                        help='config path (default: configs/ep1/r1.py)')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/r1.pth',
                        help='checkpoint path (default: ckpt/r1.pth)')
    parser.add_argument('out_dir', nargs='?', default=None,
                        help='output directory '
                             '(default: val/<checkpoint name>/, e.g. val/r1/)')
    # optional debugging knobs; production runs do not need them
    parser.add_argument('--max-frames', type=int, default=0,
                        help='only run the first N val frames (0 = full val)')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    return parser.parse_args()


def get_occ_gt(info, crop_size=128):
    path = osp.join(info['occ_path'], 'labels.npz')
    data = np.load(path)
    semantics = data['semantics']
    mask_camera = data['mask_camera'].astype(bool)
    mask_lidar = data['mask_lidar'].astype(bool)
    h, w = semantics.shape[:2]
    if h != crop_size or w != crop_size:
        if h < crop_size or w < crop_size:
            raise ValueError('crop_size %d > GT shape %s' % (crop_size, (h, w)))
        top = (h - crop_size) // 2
        left = (w - crop_size) // 2
        sl = (slice(top, top + crop_size), slice(left, left + crop_size))
        semantics = semantics[sl]
        mask_camera = mask_camera[sl]
        mask_lidar = mask_lidar[sl]
    return semantics, mask_camera, mask_lidar


def move_result_to_cpu(result):
    out = {}
    for key, value in result.items():
        if key == 'occ':
            out[key] = value
            continue
        inner = {}
        for k, v in value.items():
            if isinstance(v, torch.Tensor):
                inner[k] = v.detach().cpu()
            elif hasattr(v, 'tensor') and isinstance(v.tensor, torch.Tensor):
                v.tensor = v.tensor.detach().cpu()
                inner[k] = v
            else:
                inner[k] = v
        out[key] = inner
    return out


def main():
    args = parse_args()
    t_start = time.time()
    torch.manual_seed(0)
    np.random.seed(0)

    name = osp.splitext(osp.basename(args.checkpoint))[0]
    out_dir = args.out_dir if args.out_dir is not None else osp.join('val', name)
    out_dir = osp.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = osp.join(out_dir, 'validate_%s.json' % name)
    log_path = osp.join(out_dir, 'validate_%s.log' % name)
    bbox_prefix = osp.join(out_dir, 'bbox')

    orig_stdout = sys.stdout
    tee = Tee(orig_stdout)
    sys.stdout = tee
    try:
        print('Validate config=%s checkpoint=%s out_dir=%s' % (
            args.config, args.checkpoint, out_dir), flush=True)

        cfg = Config.fromfile(args.config)
        cfg.model.pretrained = None
        cfg.gpu_ids = [args.gpu_id]

        cfg.data.test.test_mode = True
        if cfg.data.test.get('samples_per_gpu', 1) > 1:
            cfg.data.test.samples_per_gpu = 1
        dataset = build_dataset(cfg.data.test)
        data_loader = build_dataloader(
            dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
            dist=False, shuffle=False)

        model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
        load_checkpoint(model, args.checkpoint, map_location='cpu')
        model.CLASSES = dataset.CLASSES
        model = MMDataParallel(model.cuda(), device_ids=[args.gpu_id])
        model.eval()

        total = len(dataset)
        if args.max_frames > 0:
            total = min(total, args.max_frames)
        print('Checkpoint loaded. Evaluating %d/%d val frames '
              '(bbox mAP/NDS + occ mIoU)...' % (total, len(dataset)), flush=True)

        results = []
        t0 = time.time()
        for i, data in enumerate(data_loader):
            if i >= total:
                break
            with torch.no_grad():
                result = model(return_loss=False, rescale=True, **data)
            for r in result:
                results.append(move_result_to_cpu(r))
            if i == 0 or (i + 1) % 200 == 0 or i + 1 == total:
                now = time.time()
                print('  [%5d/%5d] %.3fs/frame (elapsed %.0fs)' % (
                    i + 1, total, (now - t0) / (i + 1), now - t_start),
                    flush=True)
        infer_time = time.time() - t0

        # ---------------- occupancy mIoU ----------------
        metric = Metric_mIoU(
            num_classes=18, use_lidar_mask=False, use_image_mask=True)
        for i, res in enumerate(results):
            info = dataset.data_infos[i]
            sem_gt, mask_camera, _ = get_occ_gt(info)
            pred = res['occ']
            if tuple(pred.shape) != tuple(sem_gt.shape):
                raise ValueError(
                    'occ pred shape %s != GT shape %s at frame %d'
                    % (tuple(pred.shape), tuple(sem_gt.shape), i))
            metric.add_batch(pred.astype(np.uint8), sem_gt, None, mask_camera)
        occ_classes = list(metric.class_names)
        occ_iou = metric.per_class_iu(metric.hist)
        occ_miou = float(np.nanmean(occ_iou[:17]) * 100.0)

        # ---------------- detection mAP / NDS ----------------
        bbox_metrics = None
        mAP = None
        NDS = None
        if total == len(dataset):
            from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset
            det_results = [{'pts_bbox': r['pts_bbox']} for r in results]
            bbox_metrics = NuScenesDataset.evaluate(
                dataset, det_results, metric='bbox',
                jsonfile_prefix=bbox_prefix)
            bbox_metrics = OrderedDict(
                (k, float(v)) for k, v in bbox_metrics.items())
            mAP = bbox_metrics['pts_bbox_NuScenes/mAP']
            NDS = bbox_metrics['pts_bbox_NuScenes/NDS']
        else:
            print('WARNING: partial val run (%d/%d frames); skip official '
                  'nuScenes bbox evaluation.' % (total, len(dataset)))

        # ---------------- unified result block ----------------
        print('\n')
        print('================ RESULT ================')
        print('mAP        : %s' % ('%.4f' % mAP if mAP is not None else 'skipped'))
        print('NDS        : %s' % ('%.4f' % NDS if NDS is not None else 'skipped'))
        print('occ mIoU   : %.2f' % occ_miou)
        print('frames     : %d, %.2f ms/frame (GPU forward)' % (
            total, 1000.0 * infer_time / total))
        if bbox_metrics is not None:
            print('bbox files : %s' % bbox_prefix)
        print('========================================')

        print('\nOccupancy per-class IoU (mask_camera=True, 128^3 crop):')
        for c in range(len(occ_classes) - 1):
            v = occ_iou[c] * 100.0
            print('  %-22s %s' % (
                occ_classes[c], 'nan' if not np.isfinite(v) else '%.2f' % v))
        if bbox_metrics is not None:
            print('\nDetection metrics (nuScenes protocol):')
            for key in ['mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE']:
                print('  %-6s %.4f' % (
                    key, bbox_metrics['pts_bbox_NuScenes/' + key]))
            print('Detection per-class AP@2.0m:')
            for cls in dataset.CLASSES:
                k = 'pts_bbox_NuScenes/%s_AP_dist_2.0' % cls
                if k in bbox_metrics:
                    print('  %-22s %.4f' % (cls, bbox_metrics[k]))

        # ---------------- save summary json ----------------
        def clean(v):
            v = float(v * 100.0)
            return None if not np.isfinite(v) else round(v, 2)

        summary = OrderedDict()
        summary['mAP'] = None if mAP is None else round(float(mAP), 4)
        summary['NDS'] = None if NDS is None else round(float(NDS), 4)
        summary['occ_mIoU'] = round(occ_miou, 2)
        summary['detail'] = OrderedDict(
            config=osp.abspath(args.config),
            checkpoint=osp.abspath(args.checkpoint),
            num_frames=total,
            infer_ms_per_frame=round(1000.0 * infer_time / total, 2),
            occ=OrderedDict(
                miou=round(occ_miou, 2),
                class_names=occ_classes,
                per_class_iou=OrderedDict(
                    (occ_classes[c], clean(occ_iou[c]))
                    for c in range(len(occ_classes))),
            ),
            bbox=bbox_metrics,
            total_seconds=round(time.time() - t_start, 1),
        )
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print('\nSaved summary: %s' % json_path)
    finally:
        sys.stdout = orig_stdout

    # write log file with the RESULT block at the very top
    full = ''.join(tee.buf)
    idx = full.find('================ RESULT ================')
    if idx >= 0:
        end = full.find('========================================', idx)
        end = full.find('\n', end) + 1
        result_block = full[idx:end]
        log_text = result_block + '\n' + full
    else:
        log_text = full
    with open(log_path, 'w') as f:
        f.write(log_text)
    print('Saved log    : %s' % log_path)


if __name__ == '__main__':
    main()
