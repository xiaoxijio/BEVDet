# ep2：基于 ep1/r8 的共享 BEV 递归时序融合实验

## 0. 基线与总体思路

ep1 单帧 EfficientNetB0HZ 基线在 ~28 mAP 已经饱和：后续在 ep1 上做 depth（r7）、
class_weight（r9）等 warm-start 微调都使验证 mAP 下降（r7 0.2723、r9 0.2732，
均低于 r1 0.2805），且训练 loss 继续下降，表现为过拟合。

由于最终方案一定要带时序融合，ep2 直接以**带时序融合的模型为基线**展开实验
（不再在单帧 ep1 上找最优），基础数据和增广沿用 ep1/r8：

- backbone/neck/view transformer/BEV encoder/det+occ 头：与 ep1/r1 相同
  （EfficientNetB0HZ + CustomFPN + LSSViewTransformerOnnx + CustomResNetONNX）；
- 数据增广：ep1/r8 的 BEV 旋转 ±22.5°、缩放 0.95~1.05、翻转 + occ 体素 GT
  逆映射最近邻重采样（`LoadOccGTFromFile(crop_size=None)` +
  `BEVAug(occ_rot_scale=True, occ_crop_size=128, occ_voxel_size=0.4)`）；
- **无 depth 监督、无 heatmap class_weight、无 PMD/GridMask**（基线保持干净）。

## 1. 时序融合设计（只用上一帧融合后的 BEV 状态）

参考 BEVDet4D / BEVFormer 的时序对齐 + 融合思想，但为了后续 ONNX/NPU 编译，
全部使用标准算子，且**只维护一个上一帧融合 BEV 状态**（不使用多帧拼接或长期 memory）：

```text
curr_raw (64ch,128x128) -> 共享 bev_encoder -> shared_curr (128ch,128x128)
cur64 = downsample(shared_curr)                 # 128ch, 64x64
prev64 = 上一帧融合后的 BEV 状态 [B,128,64,64]   # 唯一递归状态
aligned64 = Gather 双线性 warp(prev64, ego-motion + bda)
delta64 = gate_fusion(cur64, aligned64)         # 零初始化残差
fused64 = cur64 + mask * delta64                # 缓存给下一帧
shared_out = shared_curr + upsample(delta64)    # 送回 128x128 检测/占用头
```

- warp 矩阵是当前帧与上一帧 ego-motion 及当前 bda 合成的 `M = G @ T @ G^-1`；
  双线性采样通过 Floor/Clamp/Gather + 四角权重乘加实现，不依赖 `grid_sample`
  或 deformable attention；
- `out_conv` 零初始化，融合初始输出严格等价于单帧 ep1/r8；首帧 `has_prev=0`
  时残差乘 0，退化为单帧；
- 训练采用 **3 帧截断展开**（t, t-1, t-2）：t-2/t-1 图像只做 no_grad 前向，
  先算上一帧融合状态 `fused_{t-1}`（detach），再融合当前帧；t-2 仅用于构造
  上一帧递归状态，**推理/部署只需要当前帧 + 缓存的 `fused64`**，不重跑上一帧；
- 融合位置在共享 `bev_encoder` 之后，检测与占用两个任务共享同一份时序 BEV。

## 2. 配置列表

| 配置 | 改动 | 目的 |
| --- | --- | --- |
| `r1.py` | ep1/r8 + 共享 BEV 递归时序融合（64×64 状态，门控残差） | **时序基线** |
| `r2_fusion_dw.py` | 融合隐藏层加零初始化 depthwise 3×3 残差（`use_hidden_dw=True`） | 增强融合空间上下文，几乎不加延迟 |
| `r3_flow.py` | 增加可学习 BEV flow 运动补偿（`use_flow=True`） | 补偿运动物体残留错位（类似 BEVFormer 可变形采样思路） |
| `r4_aug.py` | 训练增加 PMD 光度扰动 + GridMask（`use_grid_mask=True`） | 增强数据多样性、抑制过拟合 |
| `r5_iou_rare.py` | 旋转 3D GIoU loss + 放宽验证后处理（score 0.05 / topK 1000），**无 class_weight** | 改进稀有类/定位的新方法 |
| `r6_depth_aux.py` | 多 sweep 稠密深度 GT + `depth_grad_detach=True`（depth loss 只更新 depth_net，不回传共享 backbone/FPN），depth weight 0.05 | 改进版深度监督（针对 ep1/r7 失败原因） |
| `r7_fuse128.py` | 融合状态从 64×64 提升到 128×128（`state_stride=1, use_hidden_dw=True`） | 高分辨率时序融合，验证小目标/精度上限（计算/缓存约 4×） |
| `r8_gru.py` | r1 的门控残差换成纯卷积 ConvGRU（`BEVSharedTemporalGRUFusion`，1x1+dw3x3，cached state 仍 64×64） | 灵感 NeuralRecon / RecurrentBEV：单一递归隐状态 + reset/update 门，缓解重影 |
| `r9_coarse_to_fine.py` | 在 r8 上加 32×32 粗层 ConvGRU 状态 + 粗→细 top-down 条件 + 粗层 occupancy 辅助 loss（`aux_coarse_weight=0.2`） | 灵感 NeuralRecon / BEVNeXt：coarse-to-fine 多尺度金字塔与粗层监督 |
| `r10_costvol.py` | 在 r9 上加 64×64 局部 3×3 cost volume 预测残差 flow + 遮挡 gate | 灵感 SOLOFusion / MVSNet 代价体 + BEVNeXt 动态物体错位补偿 |

共同训练设置：

- 初始化：`load_from = work_dirs/ep1/ep1_r8/epoch_10_ema.pth`（ep1/r8 最终 EMA）；
  新增 `shared_temporal_fusion.*` 参数加载时缺失，其中 out_conv/flow_conv/hidden_dw
  零初始化，初始 forward 与 ep1/r8 完全等价；
- `optimizer=AdamW lr=1e-4`，`runner.max_epochs=10`，`lr_config.step=[8]`；
- `custom_hooks` 仅 `MEGVIIEMAHook(init_updates=3862, max_keep_ckpts=2)`；
- `workers_per_gpu=8`，`PrepareTemporalImageInputs(num_threads=6, with_prev2=True)`；
- 所有配置均无 depth（除 r6 改进版外）、无 class_weight、无 r7/r9 修改。

## 3. 训练命令

```bash
cd /root/BEVDet
# 基线
bash tools/dist_train.sh configs/ep2/r1.py 4 --work-dir work_dirs/ep2_r1
# 融合增强
bash tools/dist_train.sh configs/ep2/r2_fusion_dw.py 4 --work-dir work_dirs/ep2_r2_fusion_dw
# flow 运动补偿
bash tools/dist_train.sh configs/ep2/r3_flow.py 4 --work-dir work_dirs/ep2_r3_flow
# 增强数据增广
bash tools/dist_train.sh configs/ep2/r4_aug.py 4 --work-dir work_dirs/ep2_r4_aug
# GIoU + 放宽后处理
bash tools/dist_train.sh configs/ep2/r5_iou_rare.py 4 --work-dir work_dirs/ep2_r5_iou_rare
# 改进版深度监督
bash tools/dist_train.sh configs/ep2/r6_depth_aux.py 4 --work-dir work_dirs/ep2_r6_depth_aux
# 128x128 高分辨率融合
bash tools/dist_train.sh configs/ep2/r7_fuse128.py 4 --work-dir work_dirs/ep2_r7_fuse128
# 新融合三连（递进）：r8 ConvGRU -> r9 +coarse-to-fine -> r10 +cost volume
bash tools/dist_train.sh configs/ep2/r8_gru.py 4 --work-dir work_dirs/ep2_r8_gru
bash tools/dist_train.sh configs/ep2/r9_coarse_to_fine.py 4 --work-dir work_dirs/ep2_r9_coarse_to_fine
bash tools/dist_train.sh configs/ep2/r10_costvol.py 4 --work-dir work_dirs/ep2_r10_costvol
```

r8 → r9 → r10 为**递进关系**（`r9` 的 `_base_` 是 `r8`，`r10` 的 `_base_` 是 `r9`，
配置只逐层增加 `shared_temporal_fusion` 字段，其余继承）；对比时可用
r1 vs r8（ConvGRU）、r8 vs r9（coarse-to-fine + 粗层 aux）、r9 vs r10
（cost volume 运动补偿 + 遮挡 gate）逐项消融。三者均继承 r1，自动挂
`PerEpochValidateHook`，建议输出目录 `val/ep2_r8_gru/`、`val/ep2_r9_coarse_to_fine/`、
`val/ep2_r10_costvol/`（或按 work_dir 自动推导）。

## 4. 验证命令

```bash
python ep1_tools/validate_ckpt.py configs/ep2/r1.py \
    work_dirs/ep2_r1/epoch_10_ema.pth val/ep2_r1/
# 其余配置同 r1，替换 config / ckpt / 输出目录即可
```

## 4.1 训练中每 epoch 自动验证

`configs/ep2/r1.py` 的 `custom_hooks` 已挂 `PerEpochValidateHook`（ep2/r2~r7
继承 r1 配置自动生效）：每个 epoch 保存完 `epoch_<N>_ema.pth` 后，rank0 自动
加载该 EMA 权重做全量 val（与 `ep1_tools/validate_ckpt.py` 同一套数据流和
指标），结果写到 `<out_dir>/epoch_<N>/validate_<ckpt_stem>.json/.log` 及
`bbox/`；`out_dir` 默认由 work_dir 推导（`work_dirs/ep2/r1` -> `val/ep2/r1`，
`work_dirs/ep2_r1` -> `val/ep2_r1`），也可在 hook 配置里显式指定 `out_dir`。
评估前后会备份/恢复训练权重与 RNG 状态，不改变优化器参数引用，不干扰训练；
分布式训练时其余 rank 在 barrier 等待（每轮约 10~15 分钟，可用 `interval`
调整验证频率）。相关代码：`mmdet3d/core/hook/per_epoch_validate.py`，
`ep1_tools/validate_ckpt.py::evaluate_dataset`。

## 5. 已做检查

- 7 个配置均通过 `Config.fromfile` + `build_model`，train pipeline 无 `gt_depth`
  （r6 除外）；`shared_temporal_fusion` 参数加载时仅缺失新模块 key（missing=10/12/14/8，
  unexpected=0，out_conv 等零初始化）；
- r1/r6 单样本 GPU `forward_train` + backward 正常、loss 有限；
- r6 的 `depth_grad_detach=True` 使 depth loss 只更新 depth_net（代码实现于
  `LSSViewTransformerOnnx.forward/get_depth_loss`），不回传到共享 backbone/FPN。
- **待做**：部署导出需要新增时序 wrapper（输入当前帧 + 缓存 fused64 + 预计算
  ego/bda warp 矩阵 + has_prev；输出检测/占用结果 + 新 fused64），目前
  `ep1_tools/export_onnx.py` 仍是单帧接口。
