# Copyright (c) Phigent Robotics. All rights reserved.
"""从两个优化后的 ONNX 模型生成训练初始化权重。

合并后的模型（configs/ep1）包含：
  * 一份共享主干（EfficientNet-B0-HZ + CustomFPN + LSS view transformer +
    BEV encoder），现在使用 BEVDet 全范围几何（x/y ±51.2m、0.8m 网格、
    depth 59 bins），所以默认 ``--trunk-source bevdet``：共享主干 +
    BEVDet CenterHead（``pts_bbox_head``）全部来自 BEVDet ONNX，
    FlashOCC ``occ_head`` 权重仍来自 FlashOCC ONNX；
  * 旧的 FlashOcc 近场几何（±25.6m/0.4m/44 depth bins）下可选
    ``--trunk-source flashocc``。

所有模块都是无 BN（Conv + bias）结构，与 ONNX 图一一对齐，因此可直接加载
已折叠 BN 的 ONNX 权重。输出为标准 mmcv checkpoint，训练配置里用
``load_from`` 加载即可。
"""
import argparse
import os
import sys

import numpy as np
import onnx
import torch
from mmcv import Config
from onnx import numpy_helper

sys.path.insert(0, os.getcwd())
from mmdet3d.models import build_model  # noqa: E402

SHARED_PREFIXES = (
    'img_backbone.', 'img_neck.', 'img_view_transformer.',
    'img_bev_encoder_backbone.', 'img_bev_encoder_neck.')
DET_PREFIX = 'pts_bbox_head.'
OCC_PREFIX = 'occ_head.'


def collect_conv_order(model):
    """按真实前向调用顺序返回模型中所有 Conv2d 模块的名字。"""
    records = []
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(
                lambda m, i, o, n=name: records.append(n)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        # 用最小假输入依次走一遍各子模块，记录卷积调用顺序
        img = torch.zeros(1, 3, 256, 704)
        x4, x = model.img_backbone(img)
        f = model.img_neck([x4, x])
        if isinstance(f, (list, tuple)):
            f = f[0]
        model.img_view_transformer.depth_net(torch.zeros(1, f.shape[1], 16, 44))
        bev = model.img_bev_encoder_backbone(torch.zeros(1, 64, 128, 128))
        bev = model.img_bev_encoder_neck(bev)
        if isinstance(bev, (list, tuple)):
            bev = bev[0]
        model.pts_bbox_head([bev])
        model.occ_head(bev)
    model.train(was_training)
    for h in handles:
        h.remove()
    return records


def _load_init_dict(onnx_path):
    """读取 ONNX 中的全部 initializer（以及 Constant 节点常量）。"""
    graph = onnx.load(onnx_path).graph
    inits = {
        t.name: numpy_helper.to_array(t)
        for t in graph.initializer
    }
    consts = {
        n.output[0]: numpy_helper.to_array(n.attribute[0].t)
        for n in graph.node
        if n.op_type == 'Constant'
    }
    inits.update(consts)
    return graph, inits


def _conv_attrs(node):
    """提取 ONNX Conv 节点的 kernel/stride/pad/dilation/group 属性。"""
    attrs = {}
    for a in node.attribute:
        if a.name == 'kernel_shape':
            attrs['kernel_shape'] = tuple(a.ints)
        elif a.name == 'strides':
            attrs['strides'] = tuple(a.ints)
        elif a.name == 'pads':
            attrs['pads'] = tuple(a.ints)
        elif a.name == 'dilations':
            attrs['dilations'] = tuple(a.ints)
        elif a.name == 'group':
            attrs['group'] = a.i
    return attrs


def load_conv_weights(model, conv_order, onnx_path, allowed_prefixes):
    """把 ONNX 中 Conv 节点的权重/偏置加载到 PyTorch 模型。

    ONNX 中有些卷积权重保留了模块名（如 ``img_neck.*``、``pts_bbox_head.*.1``），
    直接按名字匹配；其余匿名权重（``onnx::Conv_*``）按前向顺序与 ONNX 图中的
    Conv 节点顺序一一对应，并校验 shape 和卷积属性。
    """
    graph, inits = _load_init_dict(onnx_path)
    conv_nodes = [n for n in graph.node if n.op_type == 'Conv']
    expected_weights = {name + '.weight' for name in conv_order}
    named_nodes = {
        n.input[1]: n
        for n in conv_nodes if n.input[1] in expected_weights
    }
    anon_nodes = [n for n in conv_nodes if n.input[1] not in expected_weights]
    # 每个 ONNX 卷积都应能被 conv_order 覆盖（按名字或匿名顺序）
    n_named_expected = len(named_nodes)
    if n_named_expected + len(anon_nodes) != len(conv_order):
        raise RuntimeError(
            f'{onnx_path}: conv count mismatch: onnx {len(conv_nodes)} '
            f'(named {n_named_expected}, anonymous {len(anon_nodes)}), '
            f'expected order {len(conv_order)}')

    modules = dict(model.named_modules())
    anon_idx = 0
    loaded, skipped = [], []
    for name in conv_order:
        wk = name + '.weight'
        if wk in named_nodes:
            node = named_nodes[wk]
        else:
            node = anon_nodes[anon_idx]
            anon_idx += 1
        mod = modules[name]
        do_copy = any(name.startswith(p) for p in allowed_prefixes)
        if not do_copy:
            # 非加载区域允许存在几何/来源差异（如 BEVDet ONNX 的 59-bin
            # depth_net 与当前 44-bin 模型 shape 不同），跳过校验即可
            skipped.append(name)
            continue
        w = inits[node.input[1]]
        if tuple(w.shape) != tuple(mod.weight.shape):
            raise RuntimeError(
                f'{onnx_path}: weight shape mismatch for {name}: '
                f'onnx {w.shape} vs torch {tuple(mod.weight.shape)}')
        attrs = _conv_attrs(node)
        if 'kernel_shape' in attrs and \
                attrs['kernel_shape'] != tuple(mod.kernel_size):
            raise RuntimeError(f'{name}: kernel mismatch {attrs}')
        if 'strides' in attrs and attrs['strides'] != tuple(mod.stride):
            raise RuntimeError(f'{name}: stride mismatch {attrs}')
        if 'group' in attrs and attrs['group'] != mod.groups:
            raise RuntimeError(f'{name}: group mismatch {attrs}')
        if 'dilations' in attrs and attrs['dilations'] != tuple(mod.dilation):
            raise RuntimeError(f'{name}: dilation mismatch {attrs}')
        if 'pads' in attrs:
            p = attrs['pads']
            if len(p) == 4:
                # ONNX pads 顺序为 [top, left, bottom, right]
                if p[0] != mod.padding[0] or p[1] != mod.padding[1]:
                    raise RuntimeError(
                        f'{name}: padding mismatch onnx {p} vs '
                        f'torch {mod.padding}')
        if len(node.input) < 3:
            raise RuntimeError(f'{name}: ONNX conv has no bias')
        bias = inits[node.input[2]]
        if mod.bias is None or tuple(bias.shape) != tuple(mod.bias.shape):
            raise RuntimeError(f'{name}: bias mismatch')
        mod.weight.data.copy_(
            torch.from_numpy(np.ascontiguousarray(w)))
        mod.bias.data.copy_(
            torch.from_numpy(np.ascontiguousarray(bias)))
        loaded.append(name)
    if anon_idx != len(anon_nodes):
        raise RuntimeError(
            f'{onnx_path}: unused anonymous conv nodes '
            f'{anon_idx}/{len(anon_nodes)}')
    return loaded, skipped


def load_occ_predicter(model, onnx_path):
    """把 FlashOCC ONNX 中 predicter 的两个 MatMul 权重映射到 1x1 卷积。"""
    graph, inits = _load_init_dict(onnx_path)
    matmuls = [n for n in graph.node if n.op_type == 'MatMul']
    if len(matmuls) != 2:
        raise RuntimeError(
            f'expected 2 MatMul nodes in {onnx_path}, got {len(matmuls)}')
    layer_ids = [0, 2]
    for mm, lid in zip(matmuls, layer_ids):
        w = inits[mm.input[1]]           # MatMul 中 x @ W，形状为 (in, out)
        b = inits[f'occ_head.predicter.{lid}.bias']
        conv = getattr(model.occ_head.predicter, str(lid))
        if tuple(w.shape) != (conv.in_channels, conv.out_channels):
            raise RuntimeError(
                f'predicter.{lid} MatMul weight shape {w.shape} does not '
                f'match conv ({conv.in_channels}, {conv.out_channels})')
        # Conv2d 权重为 (out, in, 1, 1)，而 MatMul 存的是 (in, out)
        conv.weight.data.copy_(
            torch.from_numpy(w.T.copy())[:, :, None, None])
        conv.bias.data.copy_(torch.from_numpy(b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='ep1 训练配置文件')
    sdk_data = ('/home/tong/LQ560_SDK_V200R001C00SPC060/npu_toolchain/'
                'common/samples/data/model')
    parser.add_argument(
        '--bevdet-onnx',
        default=sdk_data + '/bevdet/bevdet-efficientnetHz-cbgs-relu6.onnx')
    parser.add_argument(
        '--flashocc-onnx',
        default=sdk_data + '/flashocc/flashocc_opt.onnx')
    parser.add_argument(
        '--trunk-source',
        choices=['flashocc', 'bevdet'],
        default='bevdet',
        help='共享主干权重取自哪个 ONNX（新全范围几何用 bevdet，'
             '检测分支与 BEVDet ONNX 对齐）')
    parser.add_argument('--out', default='ckpts/ep1_onnx_init.pth')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    conv_order = collect_conv_order(model)
    print(f'total conv2d modules in forward order: {len(conv_order)}')

    sources = {
        'bevdet': args.bevdet_onnx,
        'flashocc': args.flashocc_onnx,
    }
    # 每个 ONNX 对应的 PyTorch 卷积模块顺序（与其计算图一致）
    conv_order_bevdet = [
        n for n in conv_order if not n.startswith(OCC_PREFIX)
    ]
    conv_order_flashocc = [
        n for n in conv_order
        if not n.startswith(DET_PREFIX)
        and not n.startswith('occ_head.predicter.')
    ]
    loaded_keys = set()

    # 1) 共享主干取自 trunk-source，occ 头取自 flashocc ONNX
    trunk_allowed = tuple(
        SHARED_PREFIXES + ((OCC_PREFIX,) if args.trunk_source == 'flashocc'
                           else ()))
    if args.trunk_source == 'flashocc':
        loaded, skipped = load_conv_weights(
            model, conv_order_flashocc, sources['flashocc'], trunk_allowed)
        print(f"flashocc (trunk+occ): loaded {len(loaded)} convs")
        for n in loaded:
            loaded_keys.add(n + '.weight')
            loaded_keys.add(n + '.bias')
        load_occ_predicter(model, sources['flashocc'])
        for lid in (0, 2):
            loaded_keys.add(f'occ_head.predicter.{lid}.weight')
            loaded_keys.add(f'occ_head.predicter.{lid}.bias')
        det_allowed = (DET_PREFIX,)
        det_loaded, _ = load_conv_weights(
            model, conv_order_bevdet, sources['bevdet'], det_allowed)
        print(f"bevdet (det head): loaded {len(det_loaded)} convs")
        for n in det_loaded:
            loaded_keys.add(n + '.weight')
            loaded_keys.add(n + '.bias')
    else:
        # 新全范围几何（±51.2m / 0.8m / depth 59）：
        # 共享主干 + 检测头全部取自 BEVDet ONNX（depth_net 123 通道匹配），
        # occ 头取自 FlashOCC ONNX
        bevdet_allowed = tuple(SHARED_PREFIXES + (DET_PREFIX,))
        loaded, _ = load_conv_weights(
            model, conv_order_bevdet, sources['bevdet'], bevdet_allowed)
        print(f"bevdet (shared trunk + det head): loaded {len(loaded)} convs")
        for n in loaded:
            loaded_keys.add(n + '.weight')
            loaded_keys.add(n + '.bias')
        occ_loaded, _ = load_conv_weights(
            model, conv_order_flashocc, sources['flashocc'], (OCC_PREFIX,))
        print(f"flashocc (occ head): loaded {len(occ_loaded)} convs")
        for n in occ_loaded:
            loaded_keys.add(n + '.weight')
            loaded_keys.add(n + '.bias')
        load_occ_predicter(model, sources['flashocc'])
        for lid in (0, 2):
            loaded_keys.add(f'occ_head.predicter.{lid}.weight')
            loaded_keys.add(f'occ_head.predicter.{lid}.bias')
    # 自检：所有参数都必须被 ONNX 权重覆盖
    sd = model.state_dict()
    missing = [k for k in sd if k not in loaded_keys]
    if missing:
        raise RuntimeError(f'parameters not initialized from ONNX: {missing}')
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            state_dict=sd,
            meta=dict(
                onnx_sources=sources,
                trunk_source=args.trunk_source,
                config=args.config)),
        args.out)
    print(f'saved checkpoint to {args.out}')


if __name__ == '__main__':
    main()
