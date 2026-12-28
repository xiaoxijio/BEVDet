#!/usr/bin/env python
"""从 ep3/r1 训练好的 EMA 权重生成新配置的 warm-start checkpoint。

用于 ep3/r5~r8 这类“结构基本不变、只改训练 loss/数据/融合分辨率”的微调实验：
  - 按新配置 build_model 并 model.init_weights()（新增层按构造零初始化）；
  - 从 --base-ckpt（默认 work_dirs/ep3_r1/epoch_20_ema.pth）复制所有同名同形状
    参数；新层/形状不匹配的层保留当前初始化（应检查其为零初始化）；
  - 保存完整 state_dict 到 --out，新配置 load_from 指向该文件即可。
"""
import argparse
import os
import sys

import torch
from mmcv import Config

sys.path.insert(0, os.getcwd())
from mmdet3d.models import build_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='新配置，如 configs/ep3/r6_depth_sweep.py')
    parser.add_argument(
        '--base-ckpt',
        default='work_dirs/ep3_r1/epoch_20_ema.pth',
        help='ep3/r1 训练好的 EMA checkpoint')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()

    ckpt = torch.load(args.base_ckpt, map_location='cpu')
    base_state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = model.state_dict()
    new_state, copied, kept = {}, [], []
    for k, v in state.items():
        if k in base_state and tuple(base_state[k].shape) == tuple(v.shape):
            new_state[k] = base_state[k].clone()
            copied.append(k)
        else:
            new_state[k] = v.clone()
            kept.append(k)

    # 自检：新增参数应为零初始化（防止随机初始化破坏 warm-start 等价性）
    for k in kept:
        if ('depth_pre.' in k or 'shared_temporal_fusion.hidden_dw.' in k \
                or 'shared_temporal_fusion.out_conv.' in k):
            if torch.count_nonzero(new_state[k]).item() != 0:
                raise RuntimeError('新增参数应为零初始化: %s' % k)
    if not copied:
        raise RuntimeError('没有从 base checkpoint 复制到任何参数')

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            state_dict=new_state,
            meta=dict(base_ckpt=args.base_ckpt, config=args.config,
                      ep3_warmstart=True)),
        args.out)
    print('copied from base: %d keys' % len(copied))
    print('kept new/init: %d keys: %s' % (len(kept), kept[:20]))
    print('saved warm-start checkpoint to %s' % args.out)


if __name__ == '__main__':
    main()
