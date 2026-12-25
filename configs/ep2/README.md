# ep2：共享 BEV 特征级时序融合（BEVDet + FlashOCC）

## 1. 方案

在 `ep1/r1` 的单帧检测 + 占用联合模型基础上，加入一份共享的 BEV 时序融合：

- **融合位置**：`bev_encoder` 之前的 64 通道 raw BEV（128x128）。上一帧保存
  的是“单帧 raw BEV”，不是递归融合后的输出，避免误差跨帧累积，也方便部署
  时缓存（64x128x128，约 4MB fp32 / 1MB int8）。
- **训练时怎么得到上一帧 BEV**：数据集提供相邻关键帧图像及外参，模型内对
  上一帧图像做 `torch.no_grad()` 前向得到上一帧 raw BEV；与部署时“缓存上一
  帧单帧 BEV”的语义一致，不做跨帧反向传播。
- **ego-motion 对齐**：用当前帧/上一帧 `ego2global` 计算
  `T = inv(E_prev) @ E_curr`，并结合当前帧 BEV 增广矩阵 `bda` 得到
  `M = G @ T @ G^-1`，把上一帧 BEV 对齐到当前帧增强坐标系。
- **标准算子 warp**：在 BEV 网格索引坐标系下计算对应坐标，`Floor + Clamp +
  Gather` 取四角，再按双线性权重乘加；越界零填充。不使用 `grid_sample` /
  deformable attention，后续可导出为 Gather/Mul/Add 标准算子。
- **零初始化门控残差融合**：
  `fused = curr + mask * gate * out_conv(relu(fuse_conv([curr, warp(prev)])))`
  其中 `out_conv` 权重/偏置为 0，初始时 fused 严格等于当前帧 raw BEV，
  加载 r1 权重后初始 forward 与 r1 完全等价。首帧没有上一帧时 `has_prev=0`，
  残差乘 0，严格退化为单帧。
- **共享给两个任务**：融合后的 raw BEV 过原有共享 `bev_encoder` 得到 128 通道
  共享 BEV 特征，再同时送入检测头 `pts_bbox_head` 和占用头 `occ_head`。

补充：检测头 `CenterHead` 本身已经包含速度 `vel` 回归分支（参与 NDS 的
mAVE）；ep2 第一版不额外加速度预测任务，先单独验证 ego-motion 时序融合
的收益。后续若要利用运动物体速度做 motion compensation，可再增加辅助速度
预测或可学习对齐。

## 2. 数据与增广

- 数据集：`NuScenesDatasetOccpancy(with_prev=True)`。`get_data_info` 根据
  `scene_token` 取 index-1 的上一关键帧 info（相机图像、sensor2ego、
  ego2global）。scene 首帧 `has_prev=0`。
- 当前帧/上一帧图像使用相同的 resize/crop/flip/rotate 参数；BEV 增广矩阵
  `bda` 共用同一份。`ep2/r1.py`、`r2_depth.py` 默认沿用 ep1 的只翻转、
  rot=0、scale=1；`r3_rot_scale.py`、`r4_depth_rot_scale.py` 开启 BEV 旋转
  ±22.5°/缩放 0.95~1.05，并复用 ep1/r8 的 occupancy 体素旋转/缩放逆映射
  重采样（`LoadOccGTFromFile(crop_size=None)` + `BEVAug(occ_rot_scale=True,
  occ_crop_size=128)`，完整 200×200 GT 变换后中心裁剪 128）。时序 warp 的
  `M = G @ T @ G^-1` 显式包含 bda 旋转/缩放/翻转，当前/上一帧对齐一致。
- **CBGS**：`configs/ep2/r1.py` 默认保留 `CBGSDataset`，以便和 r1 做控制变量
  对比，也避免去掉类别均衡后稀有类（trailer/construction_vehicle 等）进一步
  掉点。每个样本按原始 dataset index 独立取自己的上一帧，不依赖 batch 顺序，
  因此 CBGS 的重采样不会破坏时序配对。若要做“去 CBGS”消融，把
  `data.train.dataset` 直接换成 `NuScenesDatasetOccpancy`（保留
  `with_prev=True`）即可，无需改代码。注意 CBGS 会把每 epoch 样本数扩到约
  12.3 万（约 4.4 倍）。

## 3. 新增/修改文件与配置

- `mmdet3d/models/necks/temporal_fusion.py`：`BEVTemporalFusion`，ego-motion
  warp 矩阵、标准 Gather 双线性 warp、零初始化门控融合。
- `mmdet3d/models/detectors/bevdet_det_occ_temporal.py`：
  `BEVDetDetOccTemporal`，当前/上一帧前向、warp 与共享融合。
- `mmdet3d/datasets/pipelines/temporal_loading.py`：
  `PrepareTemporalImageInputs`，加载当前帧与上一帧图像/外参。
- `mmdet3d/datasets/nuscenes_dataset_occ.py`：新增 `with_prev` 选项（默认
  `False`，不影响 ep1/ep2 单帧配置）。
- 训练配置（均继承 `ep2/r1.py`，warm-start
  `work_dirs/ep1_r1/epoch_20_ema.pth`，默认 5 epochs、lr=2e-4、第 5 epoch
  降 lr，CBGS 保留）：

| 配置 | 时序融合 | 深度监督 | BEV 旋转/缩放增广（含 occ） | 说明 |
| --- | --- | --- | --- | --- |
| `r1.py` | 有 | 无 | 无（仅翻转） | 基础时序融合配置 |
| `r2_depth.py` | 有 | 有（`depth_loss_weight=0.05`） | 无（仅翻转） | 在 `r1` 上增加 `LoadPointsFromFile` + `PointToMultiViewDepth` 生成 `gt_depth`，当前帧 depth softmax 增加 LiDAR 深度 BCE；上一帧不计算深度 loss |
| `r3_rot_scale.py` | 有 | 无 | 有（rot ±22.5°、scale 0.95~1.05） | `LoadOccGTFromFile(crop_size=None)` 加载完整 200×200 GT，`BEVAug(occ_rot_scale=True, occ_crop_size=128)` 变换后裁剪 128；时序 warp 使用同一 bda |
| `r4_depth_rot_scale.py` | 有 | 有（`depth_loss_weight=0.05`） | 有（rot ±22.5°、scale 0.95~1.05） | `r2_depth` + `r3_rot_scale` 组合 |

## 4. 训练与验证

训练（4 卡，bevdet 环境）：

```bash
# r1：基础时序融合
bash tools/dist_train.sh configs/ep2/r1.py 4 --work-dir work_dirs/ep2_r1
# r2_depth：时序融合 + LiDAR 深度监督
bash tools/dist_train.sh configs/ep2/r2_depth.py 4 \
    --work-dir work_dirs/ep2_r2_depth
# r3_rot_scale：时序融合 + BEV 旋转/缩放增广
bash tools/dist_train.sh configs/ep2/r3_rot_scale.py 4 \
    --work-dir work_dirs/ep2_r3_rot_scale
# r4_depth_rot_scale：时序融合 + 深度监督 + BEV 旋转/缩放增广
bash tools/dist_train.sh configs/ep2/r4_depth_rot_scale.py 4 \
    --work-dir work_dirs/ep2_r4_depth_rot_scale
```

验证（检测 mAP/NDS + occ mIoU，把配置/权重/输出目录对应替换即可）：

```bash
python ep1_tools/validate_ckpt.py configs/ep2/r1.py \
    work_dirs/ep2_r1/epoch_5_ema.pth val/ep2_r1/
```

说明：
- `r2_depth / r4_depth_rot_scale` 的深度 loss 权重使用 `0.05`（与官方
  FlashOcc 配置一致；r7 最初用 1.0 时 depth loss 数值约 2.0，占联合总 loss
  约 70%，导致验证 mAP 明显下降）。
- `load_from` 加载 r1 EMA 权重时，日志会提示缺少 `temporal_fusion.*` 6 个
  新参数，这是预期的；它们保持初始值（其中 `out_conv` 为零，初始等价于 r1）。
- 已做的 smoke test：
  - 融合模块 identity warp 误差 0，零初始化/`mask=0` 时输出严格等于当前帧；
  - 真实 val 样本上，ep2 初始 BEV 特征与 r1 最大误差 0.0；修正
    `out_conv` 非零后，`has_prev=1` 时输出改变、`has_prev=0` 时与 r1 一致；
  - `ep1_tools/validate_ckpt.py configs/ep2/r1.py ... --max-frames 2`
    端到端推理与 occ 评估通过；
  - `r2_depth / r3_rot_scale / r4_depth_rot_scale` 配置解析、CBGS 数据集和
    样本 pipeline 均验证通过：`gt_depth` 形状 `[6,256,704]`、occ 体素输出
    `(128,128,16)`、`r3/r4` 样本 bda 带随机旋转/缩放；
  - `r4_depth_rot_scale` 单样本 CPU `forward_train` 正常输出有限 loss：
    `task0.*` 检测损失 + `loss_occ` + `loss_depth`（`depth_loss` 已生效）。
- 训练算力约为单帧的 1.5 倍左右（上一帧走 no_grad 前向），加上 CBGS 每轮
  样本数较多；如果只想先快速看趋势，可临时减少 `max_epochs` 或做去 CBGS
  消融。
- 当前导出脚本 `ep1_tools/export_onnx.py` 仍是单帧接口；时序模型部署时接口
  应改为：当前帧图像/几何输入 + 缓存的上一帧 raw BEV (B,64,128,128) +
  预计算 warp 矩阵/ego-motion + `has_prev` mask，输出当前帧融合后结果并更新
  缓存。warp 与融合均为标准算子，后续可接入导出/编译流程。
