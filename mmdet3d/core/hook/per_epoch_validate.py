# Copyright (c) OpenMMLab. All rights reserved.
"""每个 epoch 训练结束后自动验证（检测 mAP/NDS + 占用 mIoU）的 Hook。

在 rank 0 上原地依次：
  1. 读取 ``<work_dir>/epoch_<N>_ema.pth``（或 ``epoch_<N>.pth``）权重并临时
     替换到当前训练模型（先在 CPU 备份训练权重，评估后原样恢复，优化器
     Parameter 引用不变）；
  2. 用 ``cfg.data.val``（test_mode=True）构建与命令行
     ``ep1_tools/validate_ckpt.py`` 完全相同的数据流，复用其
     ``evaluate_dataset()`` 计算 mAP / NDS / occ mIoU；
  3. 结果写入 ``<out_dir>/epoch_<N>/validate_<ckpt_stem>.json/.log`` 及
     ``bbox/``。

分布式训练时只有 rank 0 执行评估，其余 rank 在 barrier 等待；非分布式
（单卡）直接执行。评估前后保存/恢复全局 RNG 状态，评估内部固定 seed=0，
不影响训练随机性。

配置示例（custom_hooks 中，放在 EMA hook 之后，priority='LOW' 保证在
checkpoint/EMA 保存完成后再评估）::

    dict(
        type='PerEpochValidateHook',
        priority='LOW',
        interval=1,
        checkpoint='ema',
        workers=2)

默认 out_dir 根据 work_dir 自动推导为 ``val/<work_dir 相对 work_dirs 的路径>``，
例如 work_dir=work_dirs/ep2/r1 -> val/ep2/r1，work_dir=work_dirs/ep2_r1 ->
val/ep2_r1；也可通过 ``out_dir`` 显式指定。
"""
import importlib.util
import os
import os.path as osp
import random

import numpy as np
import torch
import torch.distributed as dist
from mmcv.parallel import MMDataParallel
from mmcv.runner.hooks import HOOKS, Hook

__all__ = ['PerEpochValidateHook']


def _load_validate_module():
    """按文件路径加载 ep1_tools/validate_ckpt.py（避免依赖 sys.path）。"""
    repo_root = osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..'))
    path = osp.join(repo_root, 'ep1_tools', 'validate_ckpt.py')
    spec = importlib.util.spec_from_file_location(
        '_ep1_validate_ckpt', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unwrap_model(model):
    while hasattr(model, 'module'):
        model = model.module
    return model


@HOOKS.register_module()
class PerEpochValidateHook(Hook):
    """每个（或每 interval 个）epoch 训练结束后自动做 val 验证。"""

    def __init__(self,
                 interval=1,
                 start_epoch=1,
                 checkpoint='ema',
                 out_dir=None,
                 workers=2,
                 max_frames=0):
        """
        参数：
            interval (int): 每多少个 epoch 验证一次。
            start_epoch (int): 从第几个 epoch（1-based）开始验证。
            checkpoint (str): 'ema' 评估 ``epoch_N_ema.pth``（默认，找不到时
                回退到 ``epoch_N.pth``）；'model' 评估 ``epoch_N.pth``。
            out_dir (str|None): 根输出目录；None 时按 work_dir 自动推导为
                ``val/<work_dirs 之后相对路径>``，每轮再建 ``epoch_<N>`` 子目录。
            workers (int): val dataloader 进程数。
            max_frames (int): 只评估前 N 帧（调试用，0 表示全量；非全量时
                自动跳过 nuScenes bbox 官方 mAP/NDS，只输出 occ mIoU）。
        """
        self.interval = int(interval)
        self.start_epoch = int(start_epoch)
        self.checkpoint = checkpoint
        self.out_dir = out_dir
        self.workers = int(workers)
        self.max_frames = int(max_frames)

    def _resolve_checkpoint(self, runner):
        epoch = runner.epoch + 1
        stem = 'epoch_%d' % epoch
        if self.checkpoint == 'ema':
            stem += '_ema'
        path = osp.join(runner.work_dir, stem + '.pth')
        if not osp.exists(path) and self.checkpoint == 'ema':
            alt_stem = 'epoch_%d' % epoch
            alt = osp.join(runner.work_dir, alt_stem + '.pth')
            if osp.exists(alt):
                runner.logger.warning(
                    'PerEpochValidateHook: ema checkpoint %s not found, '
                    'fallback to %s', path, alt)
                path, stem = alt, alt_stem
        return path, stem

    def _resolve_out_dir(self, runner):
        if self.out_dir:
            return osp.abspath(self.out_dir)
        work_dir = osp.abspath(runner.work_dir)
        cwd = osp.abspath(os.getcwd())
        rel = osp.relpath(work_dir, cwd)
        if rel.startswith('..'):
            rel = osp.basename(work_dir)
        if rel == 'work_dirs':
            rel = ''
        elif rel.startswith('work_dirs' + os.sep):
            rel = rel[len('work_dirs') + 1:]
        return osp.join(cwd, 'val', rel) if rel else osp.join(cwd, 'val')

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        if epoch < self.start_epoch:
            return
        if not self.every_n_epochs(runner, self.interval):
            return
        distributed = dist.is_available() and dist.is_initialized()
        if distributed and dist.get_rank() != 0:
            # 其余 rank 等待 rank0 完成评估，保证各 rank 同步进入下一 epoch
            dist.barrier()
            return
        try:
            self._evaluate(runner)
        finally:
            if distributed:
                dist.barrier()

    def _get_cfg(self, runner):
        """获取训练配置：优先 runner.cfg（train.py 注入），否则读取 work_dir
        下保存的配置文件（tools/train.py 会自动把 config dump 到 work_dir）。"""
        cfg = getattr(runner, 'cfg', None)
        if cfg is not None:
            return cfg
        from mmcv import Config
        cand = sorted(
            f for f in os.listdir(runner.work_dir) if f.endswith('.py'))
        if not cand:
            raise RuntimeError(
                'PerEpochValidateHook: runner.cfg 不存在且 %s 下没有配置文件'
                % runner.work_dir)
        return Config.fromfile(osp.join(runner.work_dir, cand[0]))

    def _evaluate(self, runner):
        cfg = self._get_cfg(runner)
        epoch = runner.epoch + 1
        ckpt_path, stem = self._resolve_checkpoint(runner)
        if not osp.exists(ckpt_path):
            runner.logger.error(
                'PerEpochValidateHook: checkpoint %s not found; skip validation',
                ckpt_path)
            return
        inner = _unwrap_model(runner.model)
        params = list(inner.parameters())
        if not params or not params[0].is_cuda:
            runner.logger.error(
                'PerEpochValidateHook: model is not on GPU; skip validation')
            return

        out_dir = osp.join(self._resolve_out_dir(runner), 'epoch_%d' % epoch)

        # 保存全局 RNG 与模型状态，评估结束后原样恢复，避免干扰训练
        py_rng = random.getstate()
        np_rng = np.random.get_state()
        torch_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() \
            if torch.cuda.is_available() else None
        was_training = inner.training
        old_state = None
        eval_model = None
        try:
            old_state = {
                k: v.detach().cpu().clone()
                for k, v in inner.state_dict().items()
            }
            ckpt = torch.load(ckpt_path, map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt) \
                if isinstance(ckpt, dict) else ckpt
            try:
                missing, unexpected = inner.load_state_dict(
                    state_dict, strict=False)
            except Exception as load_err:
                # 权重与当前结构不匹配等情况：跳过验证而不是中断训练
                runner.logger.error(
                    'PerEpochValidateHook: failed to load %s (%s); '
                    'skip validation', ckpt_path, load_err)
                return
            if missing or unexpected:
                runner.logger.warning(
                    'PerEpochValidateHook: load %s missing=%d unexpected=%d',
                    ckpt_path, len(missing), len(unexpected))

            from mmdet3d.datasets import build_dataset
            dataset = build_dataset(cfg.data.val, dict(test_mode=True))
            inner.CLASSES = dataset.CLASSES
            inner.eval()
            dev = next(inner.parameters()).device
            device_id = dev.index if dev.index is not None \
                else torch.cuda.current_device()
            eval_model = MMDataParallel(inner, device_ids=[device_id])

            runner.logger.info(
                'PerEpochValidateHook: epoch %d validating %s -> %s',
                epoch, ckpt_path, out_dir)
            # 释放训练阶段缓存的显存块，避免同进程评估时 OOM
            torch.cuda.empty_cache()
            validate = _load_validate_module()
            summary = validate.evaluate_dataset(
                eval_model, dataset, out_dir, stem,
                checkpoint_path=ckpt_path,
                config_path=getattr(cfg, 'filename', '') or '',
                max_frames=self.max_frames,
                workers=self.workers)
            runner.logger.info(
                'PerEpochValidateHook: epoch %d RESULT mAP=%s NDS=%s '
                'occ_mIoU=%s', epoch, summary.get('mAP'),
                summary.get('NDS'), summary.get('occ_mIoU'))
        finally:
            if old_state is not None:
                # load_state_dict 原地拷贝回参数，优化器引用不受影响
                inner.load_state_dict(old_state)
            if was_training:
                inner.train()
            del eval_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            torch.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
