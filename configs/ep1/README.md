# ep1：BEVDet(det) + FlashOCC(occ) 单帧联合模型（r1.py / r2.py）

本目录把两个优化后的 ONNX 合并成一个训练配置：

- `bevdet-efficientnetHz-cbgs-relu6.onnx`
- `flashocc_opt.onnx`

目标模型单输入（`img [B*6, 3, 256, 704]`）同时输出 6 个检测图和 1 个 18 类占用预测，
共享 **EfficientNetB0HZ backbone + CustomFPN + LSS view transformer + BEV encoder**。

目录内两个配置文件：

| 文件 | view transformer | voxel pooling 实现 | 用途 |
| --- | --- | --- | --- |
| `r1.py` | `LSSViewTransformerOnnx` | PyTorch 标准算子（与 ONNX 一致：Gather→CumSum→GatherND/Slice/Sub→ScatterND） | 与 ONNX/部署对齐、对编译友好，默认/导出用这个结构 |
| `r2.py` | `LSSViewTransformer`（官方） | 官方 BEVPoolv2 CUDA 算子（`bev_pool_v2_ext`） | 训练更快、更省显存的变体，用于训练加速对比 |

## 0. r1.py / r2.py 区别与 BEVPoolv2 变体

`r2.py` 继承 `r1.py`（`_base_ = ['./r1.py']`），只覆盖
`model.img_view_transformer.type = 'LSSViewTransformer'`，其余全部相同。

- **BEVPoolv2（r2）**：官方 BEVDet 自带的 pooling 实现。先由
  `voxel_pooling_prepare_v2` 算出每个深度点在排序数组里的索引
  `ranks_depth / ranks_feat / ranks_bev / interval_starts / interval_lengths`，
  然后 CUDA kernel（`mmdet3d/ops/bev_pool_v2` 的 `QuickCumsumCuda`）按索引直接
  gather `depth` 和 `feat` 并累加到 BEV 网格，**不显式生成
  `[B, N, C, D, H, W]` 的视锥体大张量**，因此显存更省、训练更快；但它是自定义
  CUDA 算子，不能直接导出/编译到 NPU。
- **r1 的标准算子版**：与两个优化 ONNX 的处理方式一致，把 `depth * feat` 的
  volume 拉平后用标准 `index_select → cumsum → index_select → 差分 →
  index_copy(ScatterND)` 完成 pooling，不依赖自定义 CUDA 算子，PyTorch 图与
  导出 ONNX 图一致，适合最后编译部署；代价是会显式构造 volume 张量，训练速度
  略慢于 CUDA kernel。
- **权重完全通用**：两个配置里 view transformer 只有 `depth_net.*` 参数（shape
  相同），所以 `r1` 和 `r2` 的 state_dict key 完全一致，可以共用同一份 ONNX
  初始化权重 `ckpts/ep1_onnx_init.pth`，也可以拿 r2 训练出来的 checkpoint 在
  r1 结构下验证/导出。
- **注意**：r2 训练时保持 `accelerate=False`（默认）——训练中图像增广和 BEV
  翻转增广会逐样本改变投影几何，不能缓存第一批的 ranks；`accelerate=True`
  只适合固定外参、无增广的推理场景。r2 需要 bevdet 环境已编译好
  `mmdet3d.ops.bev_pool_v2` CUDA 扩展。
- 实测（单卡 batch 8）：r1 峰值显存 ~10.8GB、单步 ~0.61–0.67s；r2 峰值显存
  ~10.8GB、单步 ~0.36–0.50s（4×vGPU-32GB 服务器上的粗略对比）。

## 1. 两个 ONNX 的实际差异（重要）

对比 ONNX 图后确认：

| 项目 | BEVDet ONNX | FlashOcc ONNX |
| --- | --- | --- |
| 共享主干/neck/BEV encoder 权重 | 独立训练 | 独立训练（与 BEVDet 权重不同） |
| BEV 网格 x/y | `[-51.2, 51.2, 0.8]` (128×128) | `[-25.6, 25.6, 0.4]` (128×128) |
| z | `[-5, 3, 8]` | `[-1, 5.4, 6.4]` |
| depth bins | 59 (`[1, 60, 1]`, depth_net 123 通道) | 44 (`[1, 45, 1]`, depth_net 108 通道) |
| 任务头 | CenterHead(10 类) | BEVOCCHead2D(18 类 × Dz=16) |

合并后只能共享一套几何和一份主干权重，本配置选择 **FlashOcc-opt 几何 + 主干**：

- 共享主干（`img_backbone` / `img_neck` / `img_view_transformer` / `img_bev_encoder_backbone` /
  `img_bev_encoder_neck`）权重取自 `flashocc_opt.onnx`；
- `pts_bbox_head`（CenterHead）权重取自 `bevdet-efficientnetHz-cbgs-relu6.onnx`；
- `occ_head`（BEVOCCHead2D）权重取自 `flashocc_opt.onnx`；
- 检测头的 bbox coder / train_cfg / test_cfg 相应适配到 0.4m 近场网格：
  - `point_cloud_range = [-25.6, -25.6, -5, 25.6, 25.6, 3]`
  - `out_size_factor = 4`，`voxel_size = [0.1, 0.1, 0.2]`（4 × 0.1 = 0.4m/格）
  - `train_cfg.grid_size = [512, 512, 40]`，输出特征图 512/4 = 128×128
  - 检测只覆盖 ±25.6m 近场（`ObjectRangeFilter` 也过滤该范围外的 GT）。

## 2. 与 ONNX 的对齐方式 & 编译友好改动

所有模块都按 ONNX 图 1:1 实现为 **无 BN（Conv + bias）** 结构：
ONNX 导出时 BN 已折叠进前一层 Conv 的 `W' = W·γ/√(var+ε)`、`b' = (b0-μ)·γ/√(var+ε)+β`，
训练网络直接加载折叠后的 `W'`、`b'`，初始 forward 与 ONNX 数值一致，导出/编译/QAT 无需再折 BN。

具体改动：

1. `EfficientNetB0HZ`（新增 `mmdet3d/models/backbones/efficientnet_b0_hz.py`）
   - 无 SE、ReLU6（`Clip(0, 6)`）、16 个 MBConv block，返回 `[112, 16, 44]` 和 `[1280, 8, 22]` 两个特征；
   - 与 `bevdet-efficientnetHz-cbgs-relu6.onnx` / `flashocc_opt.onnx` 相同。
2. `CustomFPN`（复用现有实现，仅通过配置）
   - `in_channels=[112, 1280]`，`upsample_cfg=dict(mode='bilinear', align_corners=False)`
   - 与 ONNX 中的 `Resize`（`pytorch_half_pixel`）一致。
3. `LSSViewTransformerOnnx`（新增 `mmdet3d/models/necks/view_transformer_onnx.py`）
   - 继承 `LSSViewTransformer`，`depth_net` 为 1×1 Conv(256→44+64=108, bias=True)；
   - 重写 `voxel_pooling_v2`：用 PyTorch 标准算子复现 ONNX 的
     `volume → Gather(kept/sorted) → CumSum(dim=0) → GatherND/Slice/Sub(组内求和) → ScatterND`
     流程，不再依赖自定义 CUDA 算子 `bev_pool_v2`，训练图与导出图一致（r1.py）。
   - 已在真实样本上与原 CUDA `bev_pool_v2` 对比：相对误差 ~2.6e-5。
   - r2.py 则直接使用父类 `LSSViewTransformer` 的原生 CUDA BEVPoolv2 算子。
4. `CustomResNetONNX`（新增 `mmdet3d/models/backbones/bev_encoder_resnet.py`）
   - BEV encoder backbone 的无 BN 版本（Conv3x3+bias → ReLU 的基本残差块），
     `num_channels=[128, 256, 512]`，输出 64×64 / 32×32 / 16×16 三个尺度。
5. `FPN_LSS`（修改 `mmdet3d/models/necks/lss_fpn.py`，仅新增可选参数，默认行为不变）
   - 新增 `channels_factor`（ep1 用 1）、`align_corners`（ep1 用 False）；
   - `norm_cfg=None` 时构建无 BN 版本（Conv 带 bias，保留 `up2.4` 命名与 ONNX 对齐）。
6. `CenterHead`（复用现有实现，仅通过配置）
   - `in_channels=128`，`share_conv_channel=64`，`norm_cfg=None`、`bias=True`、
     `SeparateHead(norm_cfg=None, bias=True)`，与 ONNX 无 BN 头一致。
7. `BEVOCCHead2D`（新增 `mmdet3d/models/dense_heads/bev_occ_head.py`）
   - `final_conv`：Conv3x3(128→128, bias=True) + ReLU；
   - `predicter`：用两个 1×1 Conv（128→128 → Softplus → 128→288）实现原 FlashOCC 的
     `Linear + Softplus + Linear`，全程 NCHW，避免 `Transpose + MatMul`，对编译更友好；
   - 输出布局与 FlashOCC 一致：`(B, Dx=W, Dy=H, Dz=16, num_classes=18)`。
8. `BEVDetDetOcc`（新增 `mmdet3d/models/detectors/bevdet_det_occ.py`）
   - 继承 `BEVDet`，只多一个 `occ_head`；
   - 训练时共享一次 `extract_feat`，同时计算 `pts_bbox_head` 检测 loss 和 `occ_head` 占用 loss
     （`occ_loss_weight=1.0` 可调）。
9. `LoadOccGTFromFile`（修改 `mmdet3d/datasets/pipelines/loading.py`，仅新增可选 `crop_size`）
   - 本配置使用 `crop_size=128`，把现有 200×200 的 gts（±40m，0.4m）中心裁剪为
     `[36:164]` → 128×128（±25.6m，0.4m），等价于 SDK 的 `generate_gts_128x128.py`/`gts_opt`。
     无需重新生成或复制 GT 文件。
10. 其余仅修改注册文件：`backbones/__init__.py`、`necks/__init__.py`、
    `dense_heads/__init__.py`、`detectors/__init__.py`。

## 3. 训练设置与设计取舍

- **CBGS**：保留 `CBGSDataset` 类别均衡采样（`data.train.type='CBGSDataset'`）。
- **BEV 数据增广**：`bda_aug_conf` 关闭旋转/缩放（`rot_lim=(0, 0)`、`scale_lim=(1, 1)`），
  只保留 `flip_dx/flip_dy=0.5` 和图像增广（`PrepareImageInputs` 的 resize/rot/flip）。
  原因：占用 GT 是 3D 体素标签，`BEVAug` 只能正确翻转它，无法跟随 BEV 旋转/缩放；
  FlashOCC 官方优化配置也是同样做法。若强行开启 rot/scale 会导致 occ 监督错位。
- **不启用 depth 监督**：两个 ONNX 权重均未用显式 LiDAR depth loss 训练；先把 depth 分支作为
  view transformer 的内部概率自由学习即可，省去每个样本的 LiDAR 读取与投影开销。
  后续如需提升，可复用仓库里的 `PointToMultiViewDepth`，在现有 `depth_net` 的深度 softmax
  logits 上加训练专用 BCE（不改动推理/导出结构）。
- **暂不加入时序**：当前为单帧模型，后续再做时序改进（不采用 BEVDet 源码自带时序训练）。
- 超参：`samples_per_gpu=8`、`workers_per_gpu=4`、AdamW `lr=2e-4`、`weight_decay=1e-2`、
  warmup 200、`step=[20]`、`max_epochs=20`、`MEGVIIEMAHook`。
  实测单卡 batch 8 峰值显存约 10.8GB（32GB vGPU 可跑）；
  4 卡总 batch 32，一个 epoch ≈ 3862 iters。

## 4. 使用步骤

```bash
# 0) 数据（已由 tools/create_data_bevdet.py 生成）
#    data/nuscenes/bevdetv3-nuscenes_infos_train.pkl / _val.pkl
#    每条 info 的 occ_path 指向 data/nuscenes/gts/<scene>/<token>

# 1) 从两个 ONNX 生成初始化权重（默认读取 LQ560 SDK samples 下的两个模型）
python tools/build_onnx_init_ckpt.py configs/ep1/r1.py \
    --out ckpts/ep1_onnx_init.pth
# 也可显式指定：
# --bevdet-onnx /path/bevdet-efficientnetHz-cbgs-relu6.onnx \
# --flashocc-onnx /path/flashocc_opt.onnx

# 2) 训练（4 卡）
# r1：ONNX 对齐的标准算子 pooling（与导出/编译一致）
bash tools/dist_train.sh configs/ep1/r1.py 4 --work-dir work_dirs/ep1_r1
# r2：官方 BEVPoolv2 CUDA 算子变体（训练更快）
bash tools/dist_train.sh configs/ep1/r2.py 4 --work-dir work_dirs/ep1_r2
# 配置里 load_from='ckpts/ep1_onnx_init.pth' 会自动加载
```

## 5. 已做的验证（数值对齐）

用 onnxruntime 与 PyTorch 在相同随机输入上对比（CPU，FP32）：

- FlashOCC ONNX：neck 特征 maxdiff 1.4e-4，depth_net 输出 1.6e-4，
  voxel pooling 输出 2.9e-3（最大幅值~150，属浮点累加顺序差异），
  BEV neck 5.4e-4，occ logits maxdiff 3.6e-3（mean abs 1.7e-4）。
- BEVDet ONNX：neck 特征 1.8e-4，pooling 输出 3.7e-3，
  BEV neck 3.8e-6，6 个检测输出（reg/height/dim/rot/vel/heatmap）maxdiff ≤ 3e-5。
- 真实 nuScenes 样本 1 步训练 forward+backward 正常，所有参数均有有限梯度，
  `load_from` 初始化后 occ loss ≈0.15（说明 FlashOCC 主干+occ 头初始即对齐）。
- r1 / r2 两个配置都能 strict 加载同一份 `ckpts/ep1_onnx_init.pth` 并正常
  forward/backward；r1 与官方 CUDA BEVPoolv2 的 pooled 特征相对误差 ~2.6e-5。

## 6. 未做（按约定等训练完成后再写）

- 导出 ONNX（不固定外参，输入 ranks/映射等）；
- pth 精度验证脚本（检测 mAP/NDS + occ mIoU）；
- 编译部署代码（ORTM/量化等）。
