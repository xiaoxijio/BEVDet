# Copyright (c) Phigent Robotics. All rights reserved.
"""时序训练/验证用的图像输入 pipeline（ep2/ep3 使用）。

在当前帧输入之外，根据 ``results['prev']`` / ``results['prev2']``（由
NuScenesDatasetOccpancy ``with_prev=True/with_prev2=True`` 提供）加载上一
关键帧（以及上上关键帧）的 6 路相机图像及其 sensor2ego / ego2global 外参。
各帧使用同一套图像增广参数（resize/crop/flip/rotate），保证序列输入一致；
几何增广矩阵 bda 由后面的 ``BEVAug`` 统一生成，模型里同一序列共用当前帧 bda。

输出：
  results['img_inputs']       : 当前帧 (imgs, sensor2egos, ego2globals,
                                 intrins, post_rots, post_trans)，BEVAug 会
                                 继续往后面追加 bda。
  results['prev_img_inputs']  : 上一帧 (..., has_prev)，has_prev 形状 [1]。
  results['prev2_img_inputs'] : 上上帧 (..., has_prev2)（仅 with_prev2=True）。
"""
import numpy as np
import torch
from PIL import Image

from ..builder import PIPELINES
from .loading import PrepareImageInputs


@PIPELINES.register_module()
class PrepareTemporalImageInputs(PrepareImageInputs):
    """加载当前帧 + 上一帧（可选上上帧）多相机图像与外参。"""

    def __init__(self,
                 data_config,
                 is_train=False,
                 sequential=False,
                 opencv_pp=False,
                 with_prev2=False):
        super(PrepareTemporalImageInputs, self).__init__(
            data_config=data_config,
            is_train=is_train,
            sequential=sequential,
            opencv_pp=opencv_pp)
        self.with_prev2 = with_prev2

    def _load_prev_cam(self, info, cam_name, img_augs):
        """按当前帧同一套图像增广参数加载/处理某帧某相机图像。"""
        resize_dims, crop, flip_flag, rotate = img_augs
        cam_data = info['cams'][cam_name]
        img_prev = Image.open(cam_data['data_path'])
        img_prev = self.img_transform_core(
            img_prev,
            resize_dims=resize_dims,
            crop=crop,
            flip=flip_flag,
            rotate=rotate)
        if self.is_train and self.data_config.get('pmd', None) is not None:
            img_prev = self.photo_metric_distortion(
                img_prev, self.data_config['pmd'])
        return self.normalize_img(img_prev)

    def get_temporal_inputs(self, results, flip=None, scale=None):
        curr = results['curr']
        prev_info = results.get('prev', None)
        has_prev = (prev_info is not None and
                    float(results.get('has_prev', 0.0)) > 0.5)
        if prev_info is None:
            prev_info = curr
        has_prev_t = torch.tensor(
            [1.0 if has_prev else 0.0], dtype=torch.float32)
        if self.with_prev2:
            prev2_info = results.get('prev2', prev_info)
            has_prev2 = float(
                results.get('has_prev2', 0.0)) > 0.5 and has_prev
            has_prev2_t = torch.tensor(
                [1.0 if has_prev2 else 0.0], dtype=torch.float32)
        else:
            prev2_info = None
            has_prev2 = False
            has_prev2_t = None

        cam_names = self.choose_cams()
        results['cam_names'] = cam_names

        imgs, prev_imgs, prev2_imgs = [], [], []
        sensor2egos, ego2globals = [], []
        prev_sensor2egos, prev_ego2globals = [], []
        prev2_sensor2egos, prev2_ego2globals = [], []
        intrins, prev_intrins, prev2_intrins = [], [], []
        post_rots, post_trans = [], []
        prev_post_rots, prev_post_trans = [], []
        prev2_post_rots, prev2_post_trans = [], []
        canvas = []

        for cam_name in cam_names:
            cam_data = curr['cams'][cam_name]
            img = Image.open(cam_data['data_path'])
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            intrin = torch.Tensor(cam_data['cam_intrinsic'])
            sensor2ego, ego2global = self.get_sensor_transforms(
                curr, cam_name)

            # 当前帧采样一次图像增广，其他帧复用完全相同的增广参数
            img_augs_raw = self.sample_augmentation(
                H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dims, crop, flip_flag, rotate = img_augs_raw
            img, post_rot2, post_tran2 = self.img_transform(
                img,
                post_rot,
                post_tran,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip_flag,
                rotate=rotate)

            # 3x3 的 post_rot / post_tran（序列各帧共用同一图像增广）
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            if self.is_train and self.data_config.get('pmd', None) is not None:
                img = self.photo_metric_distortion(
                    img, self.data_config['pmd'])

            canvas.append(np.array(img))
            imgs.append(self.normalize_img(img))

            img_augs = (resize_dims, crop, flip_flag, rotate)
            if has_prev:
                prev_imgs.append(
                    self._load_prev_cam(prev_info, cam_name, img_augs))
                prev_s2e, prev_e2g = self.get_sensor_transforms(
                    prev_info, cam_name)
                prev_sensor2egos.append(prev_s2e)
                prev_ego2globals.append(prev_e2g)
            else:
                # 序列首帧没有上一帧：复用当前帧，mask=0 时模型退化单帧
                prev_imgs.append(imgs[-1])
                prev_sensor2egos.append(sensor2ego)
                prev_ego2globals.append(ego2global)

            if self.with_prev2:
                if has_prev2:
                    prev2_imgs.append(
                        self._load_prev_cam(prev2_info, cam_name, img_augs))
                    p2_s2e, p2_e2g = self.get_sensor_transforms(
                        prev2_info, cam_name)
                    prev2_sensor2egos.append(p2_s2e)
                    prev2_ego2globals.append(p2_e2g)
                else:
                    prev2_imgs.append(imgs[-1])
                    prev2_sensor2egos.append(sensor2ego)
                    prev2_ego2globals.append(ego2global)
                prev2_intrins.append(intrin)
                prev2_post_rots.append(post_rot)
                prev2_post_trans.append(post_tran)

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
        prev2_img_inputs = None
        if self.with_prev2:
            prev2_img_inputs = (
                torch.stack(prev2_imgs),
                torch.stack(prev2_sensor2egos),
                torch.stack(prev2_ego2globals),
                torch.stack(prev2_intrins),
                torch.stack(prev2_post_rots),
                torch.stack(prev2_post_trans),
                has_prev2_t,
            )
        return img_inputs, prev_img_inputs, prev2_img_inputs

    def get_inputs(self, results, flip=None, scale=None):
        img_inputs, prev_img_inputs, prev2_img_inputs = \
            self.get_temporal_inputs(results, flip=flip, scale=scale)
        results['prev_img_inputs'] = prev_img_inputs
        if prev2_img_inputs is not None:
            results['prev2_img_inputs'] = prev2_img_inputs
        return img_inputs

    def __call__(self, results):
        img_inputs, prev_img_inputs, prev2_img_inputs = \
            self.get_temporal_inputs(results)
        results['img_inputs'] = img_inputs
        results['prev_img_inputs'] = prev_img_inputs
        if prev2_img_inputs is not None:
            results['prev2_img_inputs'] = prev2_img_inputs
        return results
