# Copyright (c) OpenMMLab. All rights reserved.
import os
import mmcv
import torch
import cv2
import numpy as np
from tqdm import tqdm

from .builder import DATASETS
from .nuscenes_dataset import NuScenesDataset
from .occ_metrics import Metric_mIoU, Metric_FScore

colors_map = np.array(
    [
        [0,   0,   0, 255],  # 0 undefined
        [255, 158, 0, 255],  # 1 car  orange
        [0, 0, 230, 255],    # 2 pedestrian  Blue
        [47, 79, 79, 255],   # 3 sign  Darkslategrey
        [220, 20, 60, 255],  # 4 CYCLIST  Crimson
        [255, 69, 0, 255],   # 5 traiffic_light  Orangered
        [255, 140, 0, 255],  # 6 pole  Darkorange
        [233, 150, 70, 255], # 7 construction_cone  Darksalmon
        [255, 61, 99, 255],  # 8 bycycle  Red
        [112, 128, 144, 255],# 9 motorcycle  Slategrey
        [222, 184, 135, 255],# 10 building Burlywood
        [0, 175, 0, 255],    # 11 vegetation  Green
        [165, 42, 42, 255],  # 12 trunk  nuTonomy green
        [0, 207, 191, 255],  # 13 curb, road, lane_marker, other_ground
        [75, 0, 75, 255], # 14 walkable, sidewalk
        [255, 0, 0, 255], # 15 unobsrvd
        [0, 0, 0, 0],  # 16 undefined
        [0, 0, 0, 0],  # 16 undefined
    ])



@DATASETS.register_module()
class NuScenesDatasetOccpancy(NuScenesDataset):
    def __init__(self, with_prev=False, with_prev2=False, **kwargs):
        """参数：
            with_prev (bool): 是否在 get_data_info 中附带上一关键帧信息
                （时序训练/验证使用）；默认 False，保持 ep1 单帧行为。
            with_prev2 (bool): 是否再附带上一帧的上一关键帧信息（ep3 递归
                融合 3 帧截断展开训练使用）。
        """
        self.with_prev = with_prev
        self.with_prev2 = with_prev2
        super(NuScenesDatasetOccpancy, self).__init__(**kwargs)

    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
                - prev (dict): 上一关键帧 info（仅 with_prev=True）。
                - has_prev (float): 是否存在同一 scene 的上一帧（1/0）。
        """
        input_dict = super(NuScenesDatasetOccpancy, self).get_data_info(index)
        info = self.data_infos[index]
        # standard protocol modified from SECOND.Pytorch
        input_dict['occ_gt_path'] = info['occ_path']
        if self.with_prev:
            # infos 按 scene 分组、scene 内按 timestamp 排序；index-1 同 scene
            # 即上一关键帧，否则为 scene 首帧（无上一帧，模型 mask=0 退化为单帧）
            has_prev = False
            prev_info = info
            if index > 0:
                cand = self.data_infos[index - 1]
                if (cand.get('scene_token') == info.get('scene_token')
                        and cand.get('timestamp', 0) <= info.get('timestamp', 0)):
                    prev_info = cand
                    has_prev = True
            input_dict['prev'] = prev_info
            input_dict['has_prev'] = 1.0 if has_prev else 0.0
            if self.with_prev2:
                has_prev2 = False
                prev2_info = prev_info
                if has_prev and index > 1:
                    cand2 = self.data_infos[index - 2]
                    if (cand2.get('scene_token') == info.get('scene_token')
                            and cand2.get('timestamp', 0) <=
                            prev_info.get('timestamp', 0)):
                        prev2_info = cand2
                        has_prev2 = True
                input_dict['prev2'] = prev2_info
                input_dict['has_prev2'] = 1.0 if has_prev2 else 0.0
        return input_dict

    def evaluate(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        self.occ_eval_metrics = Metric_mIoU(
            num_classes=18,
            use_lidar_mask=False,
            use_image_mask=True)

        print('\nStarting Evaluation...')
        for index, occ_pred in enumerate(tqdm(occ_results)):
            info = self.data_infos[index]

            occ_gt = np.load(os.path.join(info['occ_path'],'labels.npz'))
            gt_semantics = occ_gt['semantics']
            mask_lidar = occ_gt['mask_lidar'].astype(bool)
            mask_camera = occ_gt['mask_camera'].astype(bool)
            # occ_pred = occ_pred
            self.occ_eval_metrics.add_batch(occ_pred, gt_semantics, mask_lidar, mask_camera)

            if index%100==0 and show_dir is not None:
                gt_vis = self.vis_occ(gt_semantics)
                pred_vis = self.vis_occ(occ_pred)
                mmcv.imwrite(np.concatenate([gt_vis, pred_vis], axis=1),
                             os.path.join(show_dir + "%d.jpg"%index))

        return self.occ_eval_metrics.count_miou()

    def vis_occ(self, semantics):
        # simple visualization of result in BEV
        semantics_valid = np.logical_not(semantics == 17)
        d = np.arange(16).reshape(1, 1, 16)
        d = np.repeat(d, 200, axis=0)
        d = np.repeat(d, 200, axis=1).astype(np.float32)
        d = d * semantics_valid
        selected = np.argmax(d, axis=2)

        selected_torch = torch.from_numpy(selected)
        semantics_torch = torch.from_numpy(semantics)

        occ_bev_torch = torch.gather(semantics_torch, dim=2,
                                     index=selected_torch.unsqueeze(-1))
        occ_bev = occ_bev_torch.numpy()

        occ_bev = occ_bev.flatten().astype(np.int32)
        occ_bev_vis = colors_map[occ_bev].astype(np.uint8)
        occ_bev_vis = occ_bev_vis.reshape(200, 200, 4)[::-1, ::-1, :3]
        occ_bev_vis = cv2.resize(occ_bev_vis,(400,400))
        return occ_bev_vis