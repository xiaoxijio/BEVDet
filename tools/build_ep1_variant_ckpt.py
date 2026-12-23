# Copyright (c) Phigent Robotics. All rights reserved.
"""基于 ep1 基础 ONNX 初始化权重生成各改进变体（r2/r3/...）的初始化权重。

r1 的基础权重 ``ckpts/ep1_onnx_init.pth`` 来自两个 ONNX 模型；r2~r6 在 r1
基础上做了结构改动（BiFPN、任务 adapter、depth 残差块、lateral 残差卷积、
neck out_channels 320），不能直接 strict 加载基础权重。本工具按配置构建
对应变体模型并生成完整 state_dict：

  * 名称和形状都相同的参数：直接复制基础权重；
  * 形状扩大（如 r6 的 out_channels 256->320、depth_net 输入 256->320）：
    把基础权重嵌入新张量的起始区域，其余位置补 0，使初始 forward 与 r1
    完全等价（多出的通道初始恒为 0）；
  * r2 残差 BiFPN：基础 CustomFPN 主路径的 ``lateral_convs`` /
    ``fpn_convs.0.conv`` 与基础权重同名同形状，直接复制；BiFPN 双向融合
    分支的节点卷积保持构造时的默认初始化，残差投影 ``out_proj`` 为零初始化
    （因此初始 forward 与 r1 完全一致）；
  * 新增的零初始化残差分支（adapter / lateral 残差 / depth 残差 / BiFPN
    out_proj）：保持构造时的 0 初始化（即初始为恒等映射），脚本会做自检。

用法：
    python tools/build_ep1_variant_ckpt.py configs/ep1/r2.py \
        --out ckpts/ep1_init_r2.pth
"""
import argparse
import os
import sys

import torch
from mmcv import Config

sys.path.insert(0, os.getcwd())
from mmdet3d.models import build_model  # noqa: E402

ZERO_INIT_PREFIXES = (
    'det_adapter.',
    'occ_adapter.',
    'img_view_transformer.depth_pre.',
    'img_neck.lateral_res_convs.',
    'img_neck.out_proj.',
)


def embed_into_larger(old, new):
    """把 old 嵌入到形状更大的 new 的起始区域，其余位置补 0。"""
    if old.dim() != new.dim():
        return None
    for od, nd in zip(old.shape, new.shape):
        if od > nd:
            return None
    out = torch.zeros_like(new)
    slices = tuple(slice(0, od) for od in old.shape)
    out[slices] = old
    return out


def build_variant_state(cfg, base_state):
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    target = model.state_dict()
    new_state = {}
    copied, embedded, special, missing = [], [], [], []

    for k, v in target.items():
        if k in base_state:
            bv = base_state[k]
            if tuple(bv.shape) == tuple(v.shape):
                new_state[k] = bv.clone()
                copied.append(k)
            else:
                emb = embed_into_larger(bv, v)
                if emb is None:
                    raise RuntimeError(
                        f'无法对齐参数 {k}: base {tuple(bv.shape)} -> '
                        f'variant {tuple(v.shape)}')
                new_state[k] = emb
                embedded.append((k, tuple(bv.shape), tuple(v.shape)))
        else:
            # 新增模块：保持构建时的初始化
            new_state[k] = v.clone()
            missing.append(k)

    # 自检：新增零初始化残差参数必须全为 0
    for k in missing:
        if k.startswith(ZERO_INIT_PREFIXES) and k.endswith(
                ('.weight', '.bias')):
            nz = int(torch.count_nonzero(new_state[k]).item())
            if nz != 0:
                raise RuntimeError(
                    f'新增残差参数 {k} 应为零初始化，但非零元素数为 {nz}')

    extra = [k for k in base_state if k not in target]
    return new_state, dict(
        copied=len(copied),
        embedded=embedded,
        special=special,
        missing=missing,
        base_extra=extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='ep1 变体训练配置文件（如 r2.py）')
    parser.add_argument('--base-ckpt', default='ckpts/ep1_onnx_init.pth')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.base_ckpt, map_location='cpu')
    base_state = ckpt['state_dict'] if isinstance(ckpt, dict) and \
        'state_dict' in ckpt else ckpt

    cfg = Config.fromfile(args.config)
    new_state, report = build_variant_state(cfg, base_state)

    print(f"copied: {report['copied']} keys")
    print(f"embedded (zero-padded channel expansion): "
          f"{len(report['embedded'])} keys")
    for item in report['embedded']:
        print(f'  embed {item[0]}: {item[1]} -> {item[2]}')
    print(f"BiFPN special-mapped: {len(report['special'])} keys")
    for k in report['special']:
        print(f'  special {k}')
    print(f"new/module-init keys: {len(report['missing'])}")
    for k in report['missing']:
        print(f'  new {k}')
    print(f"base-only keys (ignored): {len(report['base_extra'])}")
    for k in report['base_extra']:
        print(f'  ignored {k}')

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            state_dict=new_state,
            meta=dict(
                base_ckpt=args.base_ckpt,
                config=args.config,
                variant_ckpt=True)),
        args.out)
    print(f'saved variant init checkpoint to {args.out}')


if __name__ == '__main__':
    main()
