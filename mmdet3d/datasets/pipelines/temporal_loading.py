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
from concurrent.futures import ThreadPoolExecutor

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
                 with_prev2=False,
                 num_threads=0):
        super(PrepareTemporalImageInputs, self).__init__(
            data_config=data_config,
            is_train=is_train,
            sequential=sequential,
            opencv_pp=opencv_pp)
        self.with_prev2 = with_prev2
        # >0 时用线程池并行处理当前/prev/prev2 多帧图像（PIL resize/decode
        # 在 C 层释放 GIL）；只并行确定性的图像几何变换，PMD 仍按原顺序在
        # 主线程调用以保持随机流一致。默认 0 保持原顺序实现。
        self.num_threads = int(num_threads)
        # 训练早期时序关闭时由 SequentialControlHook 置 True：只加载当前帧
        # 6 张图（不读取 prev/prev2，减少 2/3 数据 CPU/IO/显存占用）；
        # DataLoader 每个 epoch 重新 fork worker（persistent_workers=False），
        # 因此 hook 修改在主进程生效后会传到新 worker。
        self.skip_prev = False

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

    def _load_core(self, path, resize_dims, crop, flip_flag, rotate):
        """仅执行确定性的图像几何增广（线程安全，不触发 numpy 随机）。"""
        img = Image.open(path)
        return self.img_transform_core(
            img,
            resize_dims=resize_dims,
            crop=crop,
            flip=flip_flag,
            rotate=rotate)

    def _compute_post_transform(self, resize, crop, flip, rotate):
        """与 ``img_transform`` 中 post_rot/post_tran 计算完全一致。"""
        post_rot = torch.eye(2)
        post_tran = torch.zeros(2)
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b
        post_tran3 = torch.zeros(3)
        post_rot3 = torch.eye(3)
        post_tran3[:2] = post_tran
        post_rot3[:2, :2] = post_rot
        return post_rot3, post_tran3

    def get_temporal_inputs(self, results, flip=None, scale=None):
        only_current = bool(getattr(self, 'skip_prev', False))
        curr = results['curr']
        prev_info = results.get('prev', None)
        has_prev = (not only_current and prev_info is not None and
                    float(results.get('has_prev', 0.0)) > 0.5)
        if prev_info is None:
            prev_info = curr
        has_prev_t = torch.tensor(
            [1.0 if has_prev else 0.0], dtype=torch.float32)
        use_prev2 = self.with_prev2 and not only_current
        if use_prev2:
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

        # 第一步：按相机顺序采样图像增广参数并准备外参（不加载大图）
        metas = []
        load_tasks = []
        for ci, cam_name in enumerate(cam_names):
            cam_data = curr['cams'][cam_name]
            with Image.open(cam_data['data_path']) as im_hdr:
                img_h, img_w = im_hdr.height, im_hdr.width
            resize, resize_dims, crop, flip_flag, rotate = \
                self.sample_augmentation(
                    H=img_h, W=img_w, flip=flip, scale=scale)
            intrin = torch.Tensor(cam_data['cam_intrinsic'])
            sensor2ego, ego2global = self.get_sensor_transforms(
                curr, cam_name)
            prev_s2e = prev_e2g = None
            if has_prev:
                prev_s2e, prev_e2g = self.get_sensor_transforms(
                    prev_info, cam_name)
            p2_s2e = p2_e2g = None
            if use_prev2 and has_prev2:
                p2_s2e, p2_e2g = self.get_sensor_transforms(
                    prev2_info, cam_name)
            metas.append(dict(
                resize=resize, crop=crop, flip=flip_flag, rotate=rotate,
                intrin=intrin, sensor2ego=sensor2ego, ego2global=ego2global,
                prev_s2e=prev_s2e, prev_e2g=prev_e2g,
                p2_s2e=p2_s2e, p2_e2g=p2_e2g))
            img_augs = (resize_dims, crop, flip_flag, rotate)
            load_tasks.append((ci, 'curr',
                               curr['cams'][cam_name]['data_path'], img_augs))
            if has_prev:
                load_tasks.append((ci, 'prev',
                                   prev_info['cams'][cam_name]['data_path'],
                                   img_augs))
            if use_prev2 and has_prev2:
                load_tasks.append((ci, 'prev2',
                                   prev2_info['cams'][cam_name]['data_path'],
                                   img_augs))

        # 第二步：并行/顺序完成所有帧×相机的确定性几何变换
        def _do_load(task):
            ci, key, path, augs = task
            resize_dims, crop, flip_flag, rotate = augs
            return ci, key, self._load_core(
                path, resize_dims, crop, flip_flag, rotate)

        core_imgs = {}
        if self.num_threads > 1 and len(load_tasks) > 1:
            n_threads = min(self.num_threads, len(load_tasks))
            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                for ci, key, img in executor.map(_do_load, load_tasks):
                    core_imgs[(ci, key)] = img
        else:
            for task in load_tasks:
                ci, key, img = _do_load(task)
                core_imgs[(ci, key)] = img

        imgs, prev_imgs, prev2_imgs = [], [], []
        sensor2egos, ego2globals = [], []
        prev_sensor2egos, prev_ego2globals = [], []
        prev2_sensor2egos, prev2_ego2globals = [], []
        intrins, prev_intrins, prev2_intrins = [], [], []
        post_rots, post_trans = [], []
        prev_post_rots, prev_post_trans = [], []
        prev2_post_rots, prev2_post_trans = [], []
        canvas = []

        # 第三步：按原顺序做 PMD + normalize，并把各帧结果整理成张量列表
        pmd_cfg = self.data_config.get('pmd', None) if self.is_train else None
        for ci, cam_name in enumerate(cam_names):
            m = metas[ci]
            post_rot, post_tran = self._compute_post_transform(
                m['resize'], m['crop'], m['flip'], m['rotate'])

            img = core_imgs[(ci, 'curr')]
            if pmd_cfg is not None:
                img = self.photo_metric_distortion(img, pmd_cfg)
            canvas.append(np.array(img))
            cur_norm = self.normalize_img(img)
            imgs.append(cur_norm)

            if not only_current:
                if has_prev:
                    prev_img = core_imgs[(ci, 'prev')]
                    if pmd_cfg is not None:
                        prev_img = self.photo_metric_distortion(
                            prev_img, pmd_cfg)
                    prev_imgs.append(self.normalize_img(prev_img))
                    prev_sensor2egos.append(m['prev_s2e'])
                    prev_ego2globals.append(m['prev_e2g'])
                else:
                    prev_imgs.append(cur_norm)
                    prev_sensor2egos.append(m['sensor2ego'])
                    prev_ego2globals.append(m['ego2global'])

                if use_prev2:
                    if has_prev2:
                        p2_img = core_imgs[(ci, 'prev2')]
                        if pmd_cfg is not None:
                            p2_img = self.photo_metric_distortion(
                                p2_img, pmd_cfg)
                        prev2_imgs.append(self.normalize_img(p2_img))
                        prev2_sensor2egos.append(m['p2_s2e'])
                        prev2_ego2globals.append(m['p2_e2g'])
                    else:
                        prev2_imgs.append(cur_norm)
                        prev2_sensor2egos.append(m['sensor2ego'])
                        prev2_ego2globals.append(m['ego2global'])
                    prev2_intrins.append(m['intrin'])
                    prev2_post_rots.append(post_rot)
                    prev2_post_trans.append(post_tran)
                prev_intrins.append(m['intrin'])
                prev_post_rots.append(post_rot)
                prev_post_trans.append(post_tran)

            intrins.append(m['intrin'])
            sensor2egos.append(m['sensor2ego'])
            ego2globals.append(m['ego2global'])
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        results['canvas'] = canvas
        img_inputs = (
            torch.stack(imgs),
            torch.stack(sensor2egos),
            torch.stack(ego2globals),
            torch.stack(intrins),
            torch.stack(post_rots),
            torch.stack(post_trans),
        )
        if only_current:
            return img_inputs, None, None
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
        if use_prev2:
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
        if prev_img_inputs is not None:
            results['prev_img_inputs'] = prev_img_inputs
        else:
            results.pop('prev_img_inputs', None)
        if prev2_img_inputs is not None:
            results['prev2_img_inputs'] = prev2_img_inputs
        else:
            results.pop('prev2_img_inputs', None)
        return img_inputs

    def __call__(self, results):
        img_inputs, prev_img_inputs, prev2_img_inputs = \
            self.get_temporal_inputs(results)
        results['img_inputs'] = img_inputs
        if prev_img_inputs is not None:
            results['prev_img_inputs'] = prev_img_inputs
        else:
            results.pop('prev_img_inputs', None)
        if prev2_img_inputs is not None:
            results['prev2_img_inputs'] = prev2_img_inputs
        else:
            results.pop('prev2_img_inputs', None)
        return results
