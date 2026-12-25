#!/usr/bin/env python
"""生成 ep3 初始化权重：MobileNetV4 预训练骨干 + r1 共享下游模块迁移初始化。

ep3 新 backbone/neck 通道与 ep1 不同（MobileNetV4 stage2/4 -> FPN [160,960]），
不能直接加载 ep1/r1 checkpoint。本工具：
  1. 按配置构建 ep3 模型并执行 model.init_weights()（backbone 自动加载
     MobileNetV4 ImageNet 预训练权重，同时初始化 head bias 等）；
  2. 从 base checkpoint（默认 r1 最终 EMA 权重）复制所有同名同形状参数：
     img_view_transformer / img_bev_encoder_* / pts_bbox_head（标准 head 时）/
     occ_head 等；形状不匹配的键（new backbone/neck/dwsep head等）保留新模块
     初始化；
  3. 保存完整 state_dict 到 --out，配置里 load_from 加载即可。

用法：
  python tools/build_ep3_init_ckpt.py configs/ep3/r1.py \
      --base-ckpt work_dirs/ep1_r1/epoch_20_ema.pth --out ckpts/ep3_init.pth
"""
import argparse
import os
import sys

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint

sys.path.insert(0, os.getcwd())
from mmdet3d.models import build_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='ep3 配置文件，如 configs/ep3/r1.py')
    parser.add_argument(
        '--base-ckpt',
        default='work_dirs/ep1_r1/epoch_20_ema.pth',
        help='用于迁移共享下游模块的 base checkpoint')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    # 初始化所有模块：MobileNetV4 backbone 会在此加载 pretrained 权重
    model.init_weights()

    base_ckpt = torch.load(args.base_ckpt, map_location='cpu')
    base_state = base_ckpt.get('state_dict', base_ckpt) \
        if isinstance(base_ckpt, dict) else base_ckpt

    state = model.state_dict()
    new_state = {}
    copied, kept = [], []
    # dwsep 检测头结构与 r1 标准 head 不同，不能按同名 key 复制 r1 检测头权重
    separate_cfg = cfg.model.get('pts_bbox_head', {}).get(
        'separate_head', {})
    skip_head_copy = bool(separate_cfg.get('use_dw_sep', False))
    for k, v in state.items():
        can_copy = (
            k in base_state
            and tuple(base_state[k].shape) == tuple(v.shape)
            and not (skip_head_copy and k.startswith('pts_bbox_head.')))
        if can_copy:
            new_state[k] = base_state[k].clone()
            copied.append(k)
        else:
            new_state[k] = v.clone()
            kept.append(k)

    # 自检：backbone 中不应意外把 base 的 EfficientNet 权重复制进来
    backbone_new = [k for k in kept if k.startswith('img_backbone.')]
    if not backbone_new:
        raise RuntimeError('未找到新的 MobileNetV4 backbone 参数')
    # 自检：时序融合输出零初始化
    for k in kept:
        if 'shared_temporal_fusion.out_conv.' in k:
            if torch.count_nonzero(new_state[k]).item() != 0:
                raise RuntimeError(
                    'shared_temporal_fusion.out_conv 应为零初始化: %s' % k)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            state_dict=new_state,
            meta=dict(
                base_ckpt=args.base_ckpt,
                config=args.config,
                ep3_init=True)),
        args.out)
    print('copied from base: %d keys' % len(copied))
    print('kept new/init: %d keys' % len(kept))
    print('new backbone keys: %d' % len(backbone_new))
    print('saved ep3 init checkpoint to %s' % args.out)


if __name__ == '__main__':
    main()
