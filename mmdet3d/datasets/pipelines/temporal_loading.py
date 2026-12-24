# Copyright (c) Phigent Robotics. All rights reserved.
"""时序训练/验证用的图像输入 pipeline（ep3 使用）。

在当前帧输入之外，根据 ``results['prev']``（由 NuScenesDatasetOccpancy
``with_prev=True`` 提供）加载上一关键帧 6 路相机图像及其 sensor2ego /
ego2global 外参。当前帧与上一帧使用同一套图像增广参数（resize/crop/
flip/rotate），保证成对输入一致；几何增广矩阵 bda 仍由后面的 ``BEVAug``
统一生成并同时用于当前帧和上一帧 BEV。

输出：
  results['img_inputs']      : 当前帧 (imgs, sensor2egos, ego2globals,
                                intrins, post_rots, post_trans)，保持与单帧
                                PrepareImageInputs 完全一致的格式，BEVAug 会
                                继续往后面追加 bda。
  results['prev_img_inputs'] : 上一帧 (prev_imgs, prev_sensor2egos,
                                prev_ego2globals, prev_intrins,
                                prev_post_rots, prev_post_trans, has_prev)；
                                  has_prev 为形状 [1] 的 0/1 tensor，首帧为 0。
"""
import numpy as np
import torch
from PIL import Image

from ..builder import PIPELINES
from .loading import PrepareImageInputs


@PIPELINES.register_module()
class PrepareTemporalImageInputs(PrepareImageInputs):
    """加载当前帧 + 上一帧多相机图像与外参，供时序 BEV 融合训练/验证使用。"""

    def __init__(self,
                 data_config,
                 is_train=False,
                 sequential=False,
                 opencv_pp=False):
        super(PrepareTemporalImageInputs, self).__init__(
            data_config=data_config,
            is_train=is_train,
            sequential=sequential,
            opencv_pp=opencv_pp)

    def get_temporal_inputs(self, results, flip=None, scale=None):
        curr = results['curr']
        prev_info = results.get('prev', curr)
        has_prev = float(results.get('has_prev', 1.0)) > 0.5
        has_prev_t = torch.tensor(
            [1.0 if has_prev else 0.0], dtype=torch.float32)

        cam_names = self.choose_cams()
        results['cam_names'] = cam_names

        imgs, prev_imgs = [], []
        sensor2egos, ego2globals = [], []
        prev_sensor2egos, prev_ego2globals = [], []
        intrins, prev_intrins = [], []
        post_rots, post_trans = [], []
        prev_post_rots, prev_post_trans = [], []
        canvas = []

        for cam_name in cam_names:
            cam_data = curr['cams'][cam_name]
            img = Image.open(cam_data['data_path'])
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            intrin = torch.Tensor(cam_data['cam_intrinsic'])
            sensor2ego, ego2global = self.get_sensor_transforms(
                curr, cam_name)

            # 当前帧先采样一次图像增广，上一帧复用完全相同的增广参数
            img_augs = self.sample_augmentation(
                H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dims, crop, flip_flag, rotate = img_augs
            img, post_rot2, post_tran2 = self.img_transform(
                img,
                post_rot,
                post_tran,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip_flag,
                rotate=rotate)

            # 3x3 的 post_rot / post_tran（当前帧与上一帧共用）
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            if self.is_train and self.data_config.get('pmd', None) is not None:
                # 若开启光度失真，当前帧与上一帧独立采样（不做像素级共享）
                img = self.photo_metric_distortion(
                    img, self.data_config['pmd'])

            canvas.append(np.array(img))
            imgs.append(self.normalize_img(img))

            if has_prev:
                prev_cam = prev_info['cams'][cam_name]
                img_prev = Image.open(prev_cam['data_path'])
                # 复用当前帧的 resize/crop/flip/rotate，保持图像增广一致
                img_prev = self.img_transform_core(
                    img_prev,
                    resize_dims=resize_dims,
                    crop=crop,
                    flip=flip_flag,
                    rotate=rotate)
                if self.is_train and self.data_config.get('pmd', None) is not None:
                    img_prev = self.photo_metric_distortion(
                        img_prev, self.data_config['pmd'])
                prev_imgs.append(self.normalize_img(img_prev))
                prev_s2e, prev_e2g = self.get_sensor_transforms(
                    prev_info, cam_name)
                prev_sensor2egos.append(prev_s2e)
                prev_ego2globals.append(prev_e2g)
            else:
                # 序列首帧没有上一帧：直接复用当前帧输入，mask=0 时模型会
                # 强制残差为 0，严格退化为单帧；避免额外解码开销
                prev_imgs.append(imgs[-1])
                prev_sensor2egos.append(sensor2ego)
                prev_ego2globals.append(ego2global)

            intrins.append(intrin)
            prev_intrins.append(intrin)
            sensor2egos.append(sensor2ego)
            ego2globals.append(ego2global)
            post_rots.append(post_rot)
            prev_post_rots.append(post_rot)
            post_trans.append(post_tran)
            prev_post_trans.append(post_tran)

        results['canvas'] = canvas
        img_inputs = (
            torch.stack(imgs),
            torch.stack(sensor2egos),
            torch.stack(ego2globals),
            torch.stack(intrins),
            torch.stack(post_rots),
            torch.stack(post_trans),
        )
        prev_img_inputs = (
            torch.stack(prev_imgs),
            torch.stack(prev_sensor2egos),
            torch.stack(prev_ego2globals),
            torch.stack(prev_intrins),
            torch.stack(prev_post_rots),
            torch.stack(prev_post_trans),
            has_prev_t,
        )
        return img_inputs, prev_img_inputs

    def get_inputs(self, results, flip=None, scale=None):
        img_inputs, prev_img_inputs = self.get_temporal_inputs(
            results, flip=flip, scale=scale)
        results['prev_img_inputs'] = prev_img_inputs
        return img_inputs

    def __call__(self, results):
        img_inputs, prev_img_inputs = self.get_temporal_inputs(results)
        results['img_inputs'] = img_inputs
        results['prev_img_inputs'] = prev_img_inputs
        return results
