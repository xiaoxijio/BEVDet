#!/usr/bin/env python
"""Validate the ep1 BEVDet(det) + FlashOCC(occ) checkpoint on nuScenes val.

Reports:
  * detection mAP / NDS (official nuScenes detection protocol, mmdet3d)
  * occupancy mIoU (18 classes, camera visibility mask, center-cropped 128^3 GT)

Only depends on the training repo (`/root/BEVDet`) and its conda env `bevdet`.
"""
import argparse
import json
import os
import os.path as osp
import time
from collections import OrderedDict

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.apis import single_gpu_test  # noqa: F401 (documents the standard path)
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

from mmdet3d.datasets.occ_metrics import Metric_mIoU


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ep1/r1.py')
    parser.add_argument('--checkpoint', default='ckpts/r1.pth')
    parser.add_argument('--eval', nargs='+', default=['bbox', 'occ'],
                        choices=['bbox', 'occ'],
                        help='metrics to report (default: bbox occ)')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='only run the first N val frames (0 = full val); '
                             'bbox eval is skipped for partial runs')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', default='',
                        help='optional json path for the metric summary')
    parser.add_argument('--bbox-out', default='work_dirs/ep1_r1/val_bbox',
                        help='directory for nuScenes results_nusc.json / metrics')
    parser.add_argument('--occ-crop', type=int, default=128,
                        help='center crop size of occupancy GT (r1 uses 128)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save-results', default='',
                        help='optional pickle path to dump raw per-frame results')
    parser.add_argument('--skip-bbox-full-check', action='store_true')
    return parser.parse_args()


def get_occ_gt(info, crop_size):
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
    """Make sure boxes/scores/labels are CPU tensors before .numpy()."""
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
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.gpu_ids = [args.gpu_id]

    # Build the val dataset exactly as tools/test.py does (cfg.data.test and
    # cfg.data.val share the same val pipeline in configs/ep1/r1.py).
    cfg.data.test.test_mode = True
    if cfg.data.test.get('samples_per_gpu', 1) > 1:
        cfg.data.test.samples_per_gpu = 1
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
        dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(), device_ids=[args.gpu_id])
    model.eval()

    total = len(dataset)
    if args.max_frames > 0:
        total = min(total, args.max_frames)
    print('Validate %s on %d/%d val frames (checkpoint: %s)' % (
        args.config, total, len(dataset), args.checkpoint), flush=True)

    results = []
    t0 = time.time()
    last_log = t0
    for i, data in enumerate(data_loader):
        if i >= total:
            break
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        for r in result:
            results.append(move_result_to_cpu(r))
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == total:
            now = time.time()
            print('[%5d/%5d] %.2fs/frame (elapsed %.0fs)' % (
                i + 1, total, (now - t0) / max(i + 1, 1), now - t_start),
                flush=True)
    infer_time = time.time() - t0
    print('Inference done in %.1fs (%.3fs/frame)' % (infer_time, infer_time / total))

    summary = OrderedDict()
    summary['config'] = osp.abspath(args.config)
    summary['checkpoint'] = osp.abspath(args.checkpoint)
    summary['num_frames'] = total
    summary['infer_seconds'] = round(infer_time, 2)
    summary['infer_ms_per_frame'] = round(1000.0 * infer_time / total, 2)

    # ------------------------------------------------------------------ occ
    if 'occ' in args.eval:
        print('\n===== Occupancy mIoU (mask_camera=True, %d^3 crop) =====' %
              args.occ_crop)
        metric = Metric_mIoU(
            num_classes=18, use_lidar_mask=False, use_image_mask=True)
        for i, res in enumerate(results):
            info = dataset.data_infos[i]
            sem_gt, mask_camera, _ = get_occ_gt(info, args.occ_crop)
            pred = res['occ']
            if tuple(pred.shape) != tuple(sem_gt.shape):
                raise ValueError(
                    'occ pred shape %s != GT shape %s at frame %d'
                    % (tuple(pred.shape), tuple(sem_gt.shape), i))
            metric.add_batch(pred.astype(np.uint8), sem_gt, None, mask_camera)
        names, miou, cnt = metric.count_miou()
        # count_miou excludes class 17 ('free') from mIoU, matching the
        # official FlashOCC/Occ3D protocol.
        def _clean(v):
            v = float(v * 100)
            return None if not np.isfinite(v) else round(v, 2)
        summary['occ'] = OrderedDict(
            num_frames=cnt,
            miou=round(float(np.nanmean(miou[:17]) * 100), 2),
            class_names=list(names),
            per_class_iou=OrderedDict(
                (str(names[c]), _clean(miou[c]))
                for c in range(len(names))),
        )

    # ----------------------------------------------------------------- bbox
    if args.save_results:
        import pickle
        os.makedirs(osp.dirname(osp.abspath(args.save_results)), exist_ok=True)
        with open(args.save_results, 'wb') as f:
            pickle.dump(results, f)
        print('Saved raw results to', args.save_results)

    if 'bbox' in args.eval:
        if total != len(dataset) and not args.skip_bbox_full_check:
            print('\nWARNING: partial val run (--max-frames %d), skip official '
                  'nuScenes bbox evaluation (requires all %d frames).'
                  % (total, len(dataset)))
        else:
            print('\n===== Detection mAP / NDS (nuScenes protocol) =====')
            from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset
            det_results = [{'pts_bbox': r['pts_bbox']} for r in results]
            os.makedirs(args.bbox_out, exist_ok=True)
            # NuScenesDatasetOccpancy overrides evaluate() for occ only, call
            # the parent implementation for the detection metric.
            bbox_metrics = NuScenesDataset.evaluate(
                dataset, det_results, metric='bbox',
                jsonfile_prefix=osp.abspath(args.bbox_out))
            summary['bbox'] = OrderedDict(
                (k, float(v)) for k, v in bbox_metrics.items())
            print('mAP = %.4f, NDS = %.4f' % (
                bbox_metrics['pts_bbox_NuScenes/mAP'],
                bbox_metrics['pts_bbox_NuScenes/NDS']))

    summary['total_seconds'] = round(time.time() - t_start, 1)
    print('\n===== Summary =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        out = args.out
        os.makedirs(osp.dirname(osp.abspath(out)), exist_ok=True)
        with open(out, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print('Saved summary to', out)


if __name__ == '__main__':
    main()
