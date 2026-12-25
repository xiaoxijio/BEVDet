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

    def before_run(self, runner):
        self.set_temporal_flag(runner, False)

    def before_train_epoch(self, runner):
        if runner.epoch > self.temporal_start_epoch:
            self.set_temporal_flag(runner, True)
