# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.runner.hooks import HOOKS, Hook
from mmdet3d.core.hook.utils import is_parallel

__all__ = ['SequentialControlHook']


@HOOKS.register_module()
class SequentialControlHook(Hook):
    """训练早期关闭时序分支、后期再开启的控制 Hook。

    兼容：
      * BEVDet4D 的 ``with_prev`` 属性（ep2 之前的用法）；
      * BEVDetDetOccTemporal 的 ``set_temporal_enabled(flag)``（ep3 共享 BEV
        递归时序融合：先单帧预热新 backbone/head，再开启 3 帧递归，节省训练
        计算并稳定收敛）。
    """

    def __init__(self, temporal_start_epoch=1):
        super().__init__()
        self.temporal_start_epoch = temporal_start_epoch

    def set_temporal_flag(self, runner, flag):
        target = runner.model
        while target is not None:
            if hasattr(target, 'set_temporal_enabled'):
                target.set_temporal_enabled(flag)
                return
            if hasattr(target, 'with_prev'):
                target.with_prev = flag
                return
            target = getattr(target, 'module', None)

    def set_pipeline_skip_prev(self, runner, skip):
        """同步 dataloader pipeline 的 skip_prev 开关（训练早期跳过 prev 加载）。"""
        loader = getattr(runner, 'data_loader', None)
        if loader is None:
            return
        dataset = getattr(loader, 'dataset', None)
        # CBGSDataset 会包装一层 .dataset
        inner = getattr(dataset, 'dataset', dataset)
        pipeline = getattr(inner, 'pipeline', None)
        transforms = getattr(pipeline, 'transforms', pipeline)
        if transforms is None:
            return
        for transform in transforms:
            if hasattr(transform, 'skip_prev'):
                transform.skip_prev = bool(skip)

    def before_run(self, runner):
        self.set_temporal_flag(runner, False)

    def before_train_epoch(self, runner):
        enable_temporal = runner.epoch > self.temporal_start_epoch
        self.set_temporal_flag(runner, enable_temporal)
        # 时序关闭的预热 epoch：pipeline 只加载当前帧 6 张图，避免白读
        # prev/prev2 的 12 张图占用大量 CPU（在 cgroup CPU 配额有限时尤其重要）
        self.set_pipeline_skip_prev(runner, not enable_temporal)
