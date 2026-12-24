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
  `bda` 共用同一份（ep2 默认仍沿用 ep1 的只翻转、rot=0、scale=1，因为占用
  体素 GT 只能跟随翻转；warp 已考虑 bda 翻转）。
- **CBGS**：`configs/ep2/r1.py` 默认保留 `CBGSDataset`，以便和 r1 做控制变量
  对比，也避免去掉类别均衡后稀有类（trailer/construction_vehicle 等）进一步
  掉点。每个样本按原始 dataset index 独立取自己的上一帧，不依赖 batch 顺序，
  因此 CBGS 的重采样不会破坏时序配对。若要做“去 CBGS”消融，把
  `data.train.dataset` 直接换成 `NuScenesDatasetOccpancy`（保留
  `with_prev=True`）即可，无需改代码。注意 CBGS 会把每 epoch 样本数扩到约
  12.3 万（约 4.4 倍）。

## 3. 新增/修改文件

- `mmdet3d/models/necks/temporal_fusion.py`：`BEVTemporalFusion`，ego-motion
  warp 矩阵、标准 Gather 双线性 warp、零初始化门控融合。
- `mmdet3d/models/detectors/bevdet_det_occ_temporal.py`：
  `BEVDetDetOccTemporal`，当前/上一帧前向、warp 与共享融合。
- `mmdet3d/datasets/pipelines/temporal_loading.py`：
  `PrepareTemporalImageInputs`，加载当前帧与上一帧图像/外参。
- `mmdet3d/datasets/nuscenes_dataset_occ.py`：新增 `with_prev` 选项（默认
  `False`，不影响 ep1/ep2）。
- `configs/ep2/r1.py`：ep2 配置，warm-start `work_dirs/ep1_r1/epoch_20_ema.pth`，
  5 epochs、lr=2e-4、第 5 epoch 降 lr（与 r2~r7 微调一致）。

## 4. 训练与验证

训练（4 卡，bevdet 环境）：

```bash
bash tools/dist_train.sh configs/ep2/r1.py 4 --work-dir work_dirs/ep2_r1
```

验证（检测 mAP/NDS + occ mIoU）：

```bash
python ep1_tools/validate_ckpt.py configs/ep2/r1.py \
    work_dirs/ep2_r1/epoch_5_ema.pth val/ep2_r1/
```

说明：
- `load_from` 加载 r1 EMA 权重时，日志会提示缺少 `temporal_fusion.*` 6 个
  新参数，这是预期的；它们保持初始值（其中 `out_conv` 为零，初始等价于 r1）。
- 已做的 smoke test：
  - 融合模块 identity warp 误差 0，零初始化/`mask=0` 时输出严格等于当前帧；
  - 真实 val 样本上，ep2 初始 BEV 特征与 r1 最大误差 0.0；修正
    `out_conv` 非零后，`has_prev=1` 时输出改变、`has_prev=0` 时与 r1 一致；
  - `ep1_tools/validate_ckpt.py configs/ep2/r1.py ... --max-frames 2`
    端到端推理与 occ 评估通过。
- 训练算力约为单帧的 1.5 倍左右（上一帧走 no_grad 前向），加上 CBGS 每轮
  样本数较多；如果只想先快速看趋势，可临时减少 `max_epochs` 或做去 CBGS
  消融。
- 当前导出脚本 `ep1_tools/export_onnx.py` 仍是单帧接口；时序模型部署时接口
  应改为：当前帧图像/几何输入 + 缓存的上一帧 raw BEV (B,64,128,128) +
  预计算 warp 矩阵/ego-motion + `has_prev` mask，输出当前帧融合后结果并更新
  缓存。warp 与融合均为标准算子，后续可接入导出/编译流程。
