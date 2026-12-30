#!/usr/bin/env python
"""在 nuScenes val 上验证 ep1 BEVDet（检测）+ FlashOCC（占用）权重。

典型用法（只需要配置路径、权重路径、输出目录）：
    python ep1_tools/validate_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/

输出（全部位于 <out_dir>；默认 val/<checkpoint 文件名>/）：
    <out_dir>/validate_<name>.json   结果汇总：开头即 mAP / NDS / occ_mIoU
    <out_dir>/validate_<name>.log    完整日志，开头即 RESULT 结果块
    <out_dir>/bbox/                  nuScenes 官方检测评估原始输出

检测（nuScenes 官方协议）与占用（18 类 mIoU，mask_camera=True，
GT 中心裁剪 128^3）始终一起评估。

本文件同时提供 evaluate_dataset()，供训练时每 epoch 自动验证的
PerEpochValidateHook（mmdet3d/core/hook/per_epoch_validate.py）复用，
保证自动验证与命令行验证的数据流、指标和输出文件格式完全一致。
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
                        help='配置路径（默认：configs/ep1/r1.py）')
    parser.add_argument('checkpoint', nargs='?', default='ckpt/r1.pth',
                        help='权重路径（默认：ckpt/r1.pth）')
    parser.add_argument('out_dir', nargs='?', default=None,
                        help='输出目录'
                             '（默认：val/<checkpoint 文件名>/，例如 val/r1/）')
    # 可选调试参数，正式评估不需要设置
    parser.add_argument('--max-frames', type=int, default=0,
                        help='只评估前 N 帧 val 数据（0 表示全量 val）')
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


def evaluate_dataset(model, dataset, out_dir, name, checkpoint_path=None,
                     config_path=None, max_frames=0, workers=4):
    """在已经加载好权重、位于 GPU 且处于 eval 模式的模型上做完整验证。

    参数：
        model: MMDataParallel 包装的 eval 模型（CUDA）。
        dataset: build_dataset 构建好的 val/test 数据集（test_mode=True）。
        out_dir (str): 结果输出目录。
        name (str): 输出文件名后缀，生成 validate_<name>.json/.log。
        checkpoint_path (str|None): 写入汇总 json 的权重路径（仅记录用）。
        config_path (str|None): 写入汇总 json 的配置路径（仅记录用）。
        max_frames (int): 只评估前 N 帧，0 表示全量（部分评估跳过 bbox 官方
            mAP/NDS 评估，只算 occ mIoU）。
        workers (int): val dataloader 进程数。

    返回：
        OrderedDict: 与 validate_<name>.json 内容一致的汇总结果。
    """
    t_start = time.time()
    torch.manual_seed(0)
    np.random.seed(0)

    out_dir = osp.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = osp.join(out_dir, 'validate_%s.json' % name)
    log_path = osp.join(out_dir, 'validate_%s.log' % name)
    bbox_prefix = osp.join(out_dir, 'bbox')

    orig_stdout = sys.stdout
    tee = Tee(orig_stdout)
    sys.stdout = tee
    summary = None
    try:
        print('Validate config=%s checkpoint=%s out_dir=%s' % (
            config_path, checkpoint_path, out_dir), flush=True)

        data_loader = build_dataloader(
            dataset, samples_per_gpu=1, workers_per_gpu=workers,
            dist=False, shuffle=False)

        total = len(dataset)
        if max_frames > 0:
            total = min(total, max_frames)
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

        # ---------------- 占用 mIoU ----------------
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

        # ---------------- 检测 mAP / NDS ----------------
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

        # ---------------- 统一结果块 ----------------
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

        # ---------------- 保存汇总 json ----------------
        def clean(v):
            v = float(v * 100.0)
            return None if not np.isfinite(v) else round(v, 2)

        summary = OrderedDict()
        summary['mAP'] = None if mAP is None else round(float(mAP), 4)
        summary['NDS'] = None if NDS is None else round(float(NDS), 4)
        summary['occ_mIoU'] = round(occ_miou, 2)
        summary['detail'] = OrderedDict(
            config=osp.abspath(config_path) if config_path else '',
            checkpoint=osp.abspath(checkpoint_path) if checkpoint_path else '',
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
        # 写日志文件，并将 RESULT 结果块放在文件最开头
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
    return summary


def main():
    args = parse_args()
    name = osp.splitext(osp.basename(args.checkpoint))[0]
    out_dir = args.out_dir if args.out_dir is not None else osp.join('val', name)

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.gpu_ids = [args.gpu_id]

    cfg.data.test.test_mode = True
    if cfg.data.test.get('samples_per_gpu', 1) > 1:
        cfg.data.test.samples_per_gpu = 1
    dataset = build_dataset(cfg.data.test)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(), device_ids=[args.gpu_id])
    model.eval()

    evaluate_dataset(
        model, dataset, out_dir, name,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        max_frames=args.max_frames,
        workers=args.workers)


if __name__ == '__main__':
    main()
