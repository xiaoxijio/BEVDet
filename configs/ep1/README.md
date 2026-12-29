# ep1：BEVDet(det) + FlashOCC(occ) 单帧联合模型（r1.py 基线 + r2~r9 改进变体）

本目录把两个优化后的 ONNX 合并成一个训练配置：

- `bevdet-efficientnetHz-cbgs-relu6.onnx`
- `flashocc_opt.onnx`

目标模型单输入（`img [B*6, 3, 256, 704]`）同时输出 6 个检测图和 1 个 18 类占用预测，
共享 **EfficientNetB0HZ backbone + CustomFPN + LSS view transformer + BEV encoder**。

目录内训练配置：`r1.py` 为基线；`r2.py`~`r9_class_weight.py` 为在 r1 基础上每次只改一处的
精度/增广改进消融配置（详见第 7、8 节）。

| 文件 | 说明 |
| --- | --- |
| `r1.py` | 基线：`LSSViewTransformerOnnx` + PyTorch 标准算子 pooling（与 ONNX 一致：Gather→Mul→CumSum→Gather→Sub/Concat→ScatterND），与部署/导出对齐、编译友好 |
| `r2.py` | 图像 neck 换残差式 `BiFPNNeck`（保留原 FPN 主路径 + 零初始化 BiFPN 双向融合分支） |
| `r3.py` | det / occ 分支各加 1 个轻量 3×3 Conv 残差 adapter |
| `r4.py` | view transformer `depth_net` 前加 3×3 Conv(256→256) 残差块 |
| `r5.py` | 图像 neck 的 lateral 1×1 后加 3×3 Conv 残差 |
| `r6.py` | 图像 neck `out_channels` 256→320（`depth_net` 输入通道同步 320） |
| `r7.py` | 增加 LiDAR 深度监督（深度 0.05，仅训练 loss，不改推理结构；训练计划 10 epoch，step=[8]） |
| `r8.py` | 仅数据增广：`BEVAug` 新增 occupancy 体素 GT 的旋转/缩放/翻转重采样，恢复 BEV 旋转 ±22.5°、缩放 0.95~1.05 的检测+占用联合训练；训练计划 10 epoch，step=[8] |
| `r9_class_weight.py` | 仅类别加权：`pts_bbox_head.class_weight=[0.8,1.0,2.0,0.8,1.8,0.8,1.2,1.5,1.0,0.8]`（不改结构/增广/推理）；训练计划 10 epoch，step=[8] |

## 0. r1.py 的 voxel pooling 说明（BEVPoolv2 标准算子版）

- **官方 BEVPoolv2 实现**：官方 BEVDet 代码里的 `LSSViewTransformer` 会调用
  `mmdet3d/ops/bev_pool_v2` 的 CUDA 自定义算子 `QuickCumsumCuda`：先由
  `voxel_pooling_prepare_v2` 算出每个深度点在排序数组里的索引
  `ranks_depth / ranks_feat / ranks_bev / interval_starts / interval_lengths`，
  然后 kernel 按索引 gather `depth` 和 `feat` 并累加到 BEV 网格。该自定义
  CUDA 算子无法直接导出/编译到 NPU，所以训练和导出都不使用它。
- **r1 的标准算子版**：与两个优化 ONNX 的处理方式一致，用标准
  `index_select（Gather）→ Mul → cumsum → index_select → 差分 →
  index_copy(ScatterND)` 完成完全相同的 pooling 数学，不依赖自定义 CUDA 算子，
  PyTorch 图与导出 ONNX 图一致，适合编译部署与直接导出。实现上做了等价优化：
  1) 先用 `voxel_pooling_prepare_v2` 给出的 `ranks_depth/ranks_feat` 只选出
     有效点的 depth 和 feat 再相乘，不再构造完整的 `[B,N,C,D,H,W]` volume；
  2) 把加权特征转置成 `(C, N_kept)` 后沿最后一维做 `cumsum(dim=1)`（GPU 上比
     `cumsum(dim=0)` 快约 6 倍），其余差分、ScatterND 写回完全相同。
  结果与原始标准算子实现仅差 fp32 累加顺序（相对 ~5e-5），与官方 CUDA
  BEVPoolv2 的数值误差也在同一量级（输出/梯度相对 ~3e-5~5e-5）。
- **关于外参/增广与 accelerate**：r1 使用 `accelerate=False`（默认），每帧都用
  当前的 `sensor2ego / ego2global / intrins / post_rots / post_trans / bda`
  动态重算投影坐标和 ranks，**支持不固定外参（相机内参、外参、图像增广、
  BEV 增广逐帧变化）**；只有 `accelerate=True` 才会缓存第一批的 ranks，那只
  适用于固定几何/无增广。

## 1. 两个 ONNX 的实际差异（重要）

对比 ONNX 图后确认：

| 项目 | BEVDet ONNX | FlashOcc ONNX |
| --- | --- | --- |
| 共享主干/neck/BEV encoder 权重 | 独立训练 | 独立训练（与 BEVDet 权重不同） |
| BEV 网格 x/y | `[-51.2, 51.2, 0.8]` (128×128) | `[-25.6, 25.6, 0.4]` (128×128) |
| z | `[-5, 3, 8]` | `[-1, 5.4, 6.4]` |
| depth bins | 59 (`[1, 60, 1]`, depth_net 123 通道) | 44 (`[1, 45, 1]`, depth_net 108 通道) |
| 任务头 | CenterHead(10 类) | BEVOCCHead2D(18 类 × Dz=16) |

**当前配置（2026-12-23 起）选择 BEVDet 全范围几何 + 主干**，以恢复官方
全范围检测 mAP（官方 BEVDet 优化模型固定外参 mAP 0.3039 / NDS 0.3877）：

- 共享主干（`img_backbone` / `img_neck` / `img_view_transformer` /
  `img_bev_encoder_backbone` / `img_bev_encoder_neck`）和
  `pts_bbox_head`（CenterHead）权重全部取自 `bevdet-efficientnetHz-cbgs-relu6.onnx`；
- `occ_head`（BEVOCCHead2D）权重仍取自 `flashocc_opt.onnx`；
- 几何：
  - `point_cloud_range = [-51.2, -51.2, -5, 51.2, 51.2, 3]`
  - `grid_config`: x/y `[-51.2, 51.2, 0.8]`（128×128，0.8m/格），
    z `[-5, 3, 8]`，depth `[1, 60, 1]`（59 bins，depth_net 123 通道）
  - `out_size_factor = 8`，`voxel_size = [0.1, 0.1, 0.2]`（8 × 0.1 = 0.8m/格）
  - `train_cfg.grid_size = [1024, 1024, 40]`，输出特征图 1024/8 = 128×128
  - `post_center_range = [-61.2, -61.2, -10, 61.2, 61.2, 10]`
- 占用分支：从共享 128×128（±51.2m@0.8m）BEV 特征**中心裁剪 64×64**
  （±25.6m@0.8m），再双线性上采样（`align_corners=False`）到 128×128 送入
  `occ_head`；occ GT 仍用 `LoadOccGTFromFile(crop_size=128)` 的
  128×128@0.4m 中心裁剪标签（配置项
  `model.occ_bev_crop_size=64`、`model.occ_bev_resize_size=128`）。
- 为什么用 128×128@0.8m 而不是 0.4m：
  - ±51.2m 若用 0.4m 需要 256×256 网格，BEV encoder/neck/det head 计算量
    和显存变为 4 倍，训练 batch16 易 OOM、NPU 延迟也显著增加；
  - 128×128@0.8m 与官方 BEVDet ONNX 几何完全一致（可直接加载整个检测分支
    的权重），BEV encoder/neck/head 计算量与之前 128×128 配置相同；
  - 代价是 occ 输入的有效空间分辨率由 0.4m 变为 0.8m（上采样只恢复网格
    尺寸，不恢复丢失细节），occ mIoU 需要微调验证；若后续 occ mIoU 下降
    不可接受，再考虑 256×256@0.4m 或双分支方案。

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
   - 继承 `LSSViewTransformer`，`depth_net` 为 1×1 Conv(256→59+64=123, bias=True)；
   - 重写 `voxel_pooling_v2`：用 PyTorch 标准算子复现 ONNX 的
     `Gather → Mul → CumSum → Gather → Sub/Concat(组内差分) → ScatterND`
     流程，不再依赖自定义 CUDA 算子 `bev_pool_v2`，训练图与导出图一致（r1.py）；
   - 优化：按 ranks 选有效点后转置为 `(C, N_kept)` 沿最后一维 `cumsum(dim=1)`，
     与原始实现仅 fp32 舍入差异（输出/梯度相对 ~5e-5），与 CUDA `bev_pool_v2`
     也在同一误差量级。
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
     （`occ_loss_weight=1.0` 可调）；
   - `_occ_feat` 支持 `occ_bev_crop_size=64` 中心裁剪 + `occ_bev_resize_size=128`
     双线性上采样，再送入 `occ_head`（检测分支使用完整 128×128 全范围特征）。
9. `LoadOccGTFromFile`（修改 `mmdet3d/datasets/pipelines/loading.py`，仅新增可选 `crop_size`）
   - 本配置使用 `crop_size=128`，把现有 200×200 的 gts（±40m，0.4m）中心裁剪为
     `[36:164]` → 128×128（±25.6m，0.4m），等价于 SDK 的 `generate_gts_128x128.py`/`gts_opt`。
     无需重新生成或复制 GT 文件。
10. 其余仅修改注册文件：`backbones/__init__.py`、`necks/__init__.py`、
    `dense_heads/__init__.py`、`detectors/__init__.py`。

## 3. 训练设置与设计取舍

- **CBGS**：保留 `CBGSDataset` 类别均衡采样（`data.train.type='CBGSDataset'`）。
- **BEV 数据增广**：r1（以及 r2~r7 变体）的 `bda_aug_conf` 关闭旋转/缩放
  （`rot_lim=(0, 0)`、`scale_lim=(1, 1)`），只保留 `flip_dx/flip_dy=0.5` 和
  图像增广（`PrepareImageInputs` 的 resize/rot/flip）。原因：占用 GT 是离散
  3D 体素标签，`BEVAug` 原先只实现了翻转，直接开启 BEV 旋转/缩放会导致
  occupancy 监督错位（FlashOCC 官方优化配置也是同样做法）。
  **r8 已补齐 occ 旋转/缩放重采样**：`BEVAug` 新增 `occ_rot_scale=True` 时，
  对 `voxel_semantics / mask_lidar / mask_camera` 做与检测框相同 bda 的 XY
  最近邻逆映射并中心裁剪；`r8.py` 联合开启 `rot_lim=(-22.5, 22.5)`、
  `scale_lim=(0.95, 1.05)`，详见第 7.1 节和第 8 节。
- **不启用 depth 监督**：两个 ONNX 权重均未用显式 LiDAR depth loss 训练；先把 depth 分支作为
  view transformer 的内部概率自由学习即可，省去每个样本的 LiDAR 读取与投影开销。
  后续如需提升，可复用仓库里的 `PointToMultiViewDepth`，在现有 `depth_net` 的深度 softmax
  logits 上加训练专用 BCE（不改动推理/导出结构）。
- **暂不加入时序**：当前为单帧模型，后续再做时序改进（不采用 BEVDet 源码自带时序训练）。
- 超参：`samples_per_gpu=16`（4 卡总 batch 64，与官方 BEVDet CBGS
  一致）、`workers_per_gpu=4`、AdamW `lr=2e-4`、`weight_decay=1e-2`、warmup 200、
  `step=[20]`、`max_epochs=20`、`MEGVIIEMAHook`。batch 16 显存峰值约 22GB
  （32GB vGPU 可跑）。

## 4. 使用步骤

```bash
# 0) 数据（已由 tools/create_data_bevdet.py 生成）
#    data/nuscenes/bevdetv3-nuscenes_infos_train.pkl / _val.pkl
#    每条 info 的 occ_path 指向 data/nuscenes/gts/<scene>/<token>

# 1) 从两个 ONNX 生成初始化权重
#    当前新几何：共享主干+检测头取自 BEVDet ONNX，occ 头取自 FlashOCC ONNX
#    （--trunk-source 默认已改为 bevdet；服务器 ONNX 已放在 ckpts/onnx/ 下）
python tools/build_onnx_init_ckpt.py configs/ep1/r1.py \
    --trunk-source bevdet \
    --bevdet-onnx ckpts/onnx/bevdet-efficientnetHz-cbgs-relu6.onnx \
    --flashocc-onnx ckpts/onnx/flashocc_opt.onnx \
    --out ckpts/ep1_onnx_init.pth
# 也可显式指定：
# --bevdet-onnx /path/bevdet-efficientnetHz-cbgs-relu6.onnx \
# --flashocc-onnx /path/flashocc_opt.onnx

# 2) 训练（4 卡，标准算子 pooling，与导出/编译完全一致，samples_per_gpu=16）
bash tools/dist_train.sh configs/ep1/r1.py 4 --work-dir work_dirs/ep1_r1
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
- r1 能 strict 加载 `ckpts/ep1_onnx_init.pth` 并正常 forward/backward；
  与官方 CUDA BEVPoolv2 的 pooled 特征/梯度相对误差在 fp32 舍入量级
  （~3e-5~5e-5）。

## 6. 训练后工具（验证 / 可视化 / 导出 / 编译）

以下工具统一在 3090 的 `/home/fjm/tong/BEVDet` 仓库中运行（`conda activate bevdet`），
命令只需给出配置路径、模型路径、输出路径：

- **精度验证**：`ep1_tools/validate_ckpt.py`（说明：`ep1_tools/README_validate.md`）。
  `python ep1_tools/validate_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/`
  检测 mAP/NDS 与占用 mIoU 一次评估完成，结果全部写入 `val/r1/`
  （`val/r1/validate_r1.json`、`val/r1/validate_r1.log` 开头即 mAP/NDS/occ mIoU，`val/r1/bbox/pts_bbox/` 为 nuScenes 原始评估文件）。
  全量 val 6019 帧（当前 `ckpt/r1.pth`，新几何配置、训练未完成）：mAP 0.2853 / NDS 0.3839，occ mIoU 28.22。
- **可视化**：`ep1_tools/visualize_ckpt.py`（说明：`ep1_tools/README_visualize.md`）。
  `python ep1_tools/visualize_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/visualize_r1.html`
  生成离线 HTML 回放页（6 相机 3D 框 + BEV 检测 + 占用预测/真值 + 阈值/播放控制）。
- **导出 ONNX（v2 分块体素池化接口）**：`ep1_tools/export_onnx.py`（说明：`ep1_tools/README_export.md`）。
  `python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx`
  输入 4 个：`img [6,3,256,704]`、`ranks_depth/ranks_feat [263936]`、`chunk_voxel [16496]`
  （CHUNK_SIZE=16, CHUNK_CAP=16496）；输出 6 个检测头 + `occ_logits [1,16,18,128,128]`
  （float32，OMG 编译配置转为 Quantized UINT8，板端 CPU argmax）。ONNX 共 190 算子全部
  LQ560ProV200 NPU Supported；分块体素池化消除了旧版全长 CumSum（板端 54ms 且量化尺度
  87.9 破坏 INT8 精度）。
  `onnx/r1.onnx` 只放模型文件；校验记录写 `val/r1/export_r1.txt`；校准/帧数据由脚本直接写入
  `../Compilation/data/model/BEVDet/r1.onnx`、`../Compilation/data/BEVDet/calibration/` 与 `frames/`。
- **编译部署**：`/home/fjm/tong/Compilation/app/BEVDet`（说明：该目录 `README.md`）。
  OMG 编译生成 `tmp_models/BEVDet.ortm`（23,767,829 字节，190 ops 全支持）；`bash 05_inference.sh`
  归档 PC 仿真估算到 `results/<tag>/latest/summary.txt`（v2：约 3.8 s PC 墙钟，16.06 fps /
  62.28 ms/帧单核估算，仅作趋势参考）。板端部署工程见
  `sdk/main/component/media/npu/samples/app/BEVDet`（v2 异步双缓冲 + 半分辨率预处理 +
  分块池化，板端实测纯 NPU 执行 75.7ms、稳态流水线约 78–80ms/帧，README 见该目录）。

## 7. 精度/增广改进变体配置（r2 ~ r9）

> 所有变体都在 `r1.py` 基础上**只改一处**（`_base_ = ['./r1.py']`），
> 所有变体继承 r1 的新几何：BEVDet 全范围 `±51.2m / 0.8m`（128×128）、
> depth 59 bins，occ 从共享 BEV 中心裁 `±25.6m` 再上采样 128×128；
> 保留 CBGS；r2~r7 按原约定不改 occ loss/数据增广，r8 仅新增 occupancy
> 体素 GT 的旋转/缩放/翻转重采样，使检测与占用可联合开启完整 BEV 增广。
> 新增结构/增广全部保持**无 BN + 标准算子**，对 NPU 编译/导出友好；
> r8 只改训练数据增广，不改变模型结构和推理计算图。

| 配置 | 改动部位 | 改动内容 | 可变参数 | 参数量 | 初始化权重 |
| --- | --- | --- | --- | --- | --- |
| `r1.py` | — | 基线（ONNX 对齐标准算子 pooling） | — | 18.27M | `ckpts/ep1_onnx_init.pth` |
| `r2.py` | 图像 neck | `CustomFPN` → 残差式 `BiFPNNeck`（原 FPN 主路径 + 零初始化 BiFPN 双向融合分支，重复 2 次） | `num_repeats`、`out_channels` | 21.88M | `ckpts/ep1_r1_to_r2.pth` |
| `r3.py` | det / occ 任务分支 | BEV 特征后各加 1 个零初始化 3×3 Conv 残差 adapter | `channels` | 18.57M | `ckpts/ep1_r1_to_r3.pth` |
| `r4.py` | view transformer | `depth_net` 前加 1 个零初始化 3×3 Conv(256→256) 残差块 | — | 18.86M | `ckpts/ep1_r1_to_r4.pth` |
| `r5.py` | 图像 neck | 每个 lateral 1×1 卷积后加 1 个零初始化 3×3 Conv 残差 | — | 19.45M | `ckpts/ep1_r1_to_r5.pth` |
| `r6.py` | 图像 neck + view transformer | `img_neck.out_channels` 256→320，`depth_net` 输入通道 256→320 | `out_channels` | 18.70M | `ckpts/ep1_r1_to_r6.pth` |
| `r7.py` | 训练（仅 loss） | 增加 LiDAR 深度监督（`depth_loss_weight=0.05`，logits softmax 交叉熵） | `depth_loss_weight` | 18.27M | `ckpts/ep1_r1_to_r7.pth` |
| `r8.py` | 数据增广（检测+占用联合训练） | `BEVAug` 新增 occ 体素 GT 的 XY 旋转/缩放/翻转重采样（完整 200×200 GT 变换后中心裁剪 128）；恢复 BEV 旋转 ±22.5°、缩放 0.95~1.05 | `occ_rot_scale`、`occ_crop_size`、`occ_voxel_size` | 18.27M | `ckpts/ep1_r1_to_r8.pth` |
| `r9_class_weight.py` | 训练（仅 loss） | 只增加稀有类 heatmap `class_weight`（car 0.8 / construction 2.0 / trailer 1.8 / bicycle 1.5 / motorcycle 1.2 等） | `class_weight` | 18.27M | `ckpts/ep1_r1_to_r9.pth` |

### 7.1 各变体说明

**r2.py：图像残差式 BiFPN neck**（`mmdet3d/models/necks/bifpn_neck.py`）

- 原 `CustomFPN` 是最基础的 FPN：两个 1×1 lateral → P5 上采样与 P4 相加 →
  一个 3×3 fpn conv。`BiFPNNeck` **保留这条原始 FPN 主路径**（`lateral_convs`
  和 `fpn_convs.0` 与 r1 同名同结构，可直接加载 r1 / ONNX 权重），并联一个
  BiFPN 风格的双向加权融合分支，每次 repeat 含 3 个节点：
  `P4_td = Conv3x3(fuse(P4, Up(P5)))` →
  `P5_out = Conv3x3(fuse(P5, MaxPool2d(P4_td)))` →
  `P4_out = Conv3x3(fuse(P4, Up(P5_out)))`，
  `fuse` 为 fast normalized fusion：`w = ReLU(w_raw)/(sum(w_raw)+1e-4)`，
  每个节点 2 个可学习标量权重。分支输出经零初始化的 1×1 `out_proj` 以残差
  形式加到主路径：
  `out = fpn_conv(P4 + Up(P5)) + out_proj(BiFPN(P4, P5))`。
- 初始时 `out_proj` 权重/偏置为 0，因此**初始 forward 与 r1 逐位一致**
  （已实测 maxdiff=0.0）；训练时先学习 `out_proj`，随后 BiFPN 节点学习
  多尺度融合残差。
- 全程无 BN（Conv + bias + ReLU），上采样 bilinear `align_corners=False`，
  下采样 `MaxPool2d(kernel=2, stride=2)`，全部标准算子；输出仍为 P4 单尺度
  `(B, out_channels, 16, 44)`，下游 view transformer 不变。
- 注意：第一版 r2 采用“纯 BiFPN 替换 + 把 r1 的 fpn_conv 权重 ×2 复制到
  全部 6 个串行节点”的初始化，导致激活爆炸/ReLU 截断，详见 7.4 节。

**r3.py：检测/占用分支残差 adapter**（新增 `mmdet3d/models/necks/task_adapter.py`）

- 共享 BEV 特征 `img_feats[0]`（128 通道）同时送入两个任务分支，各分支先过
  `TaskResidualAdapter`：`out = x + Conv3x3(ReLU(x))`，3×3 Conv 权重/偏置
  零初始化，初始时 adapter 为恒等映射；两个分支可各自学习任务相关的 BEV
  特征调整（避免共享特征被单一任务主导）。
- 配置：`model.det_adapter` / `model.occ_adapter` 分别对应 CenterHead 和
  BEVOCCHead2D；`BEVDetDetOcc` 在 train / test / forward_dummy 中统一应用。

**r4.py：depth 分支 3×3 残差块**（修改 `view_transformer_onnx.py`）

- `LSSViewTransformerOnnx` 新增 `depth_pre_residual=True`：在 1×1 `depth_net`
  （256→108）之前增加 `x = x + Conv3x3(ReLU(x))`（256→256，零初始化），
  初始恒等；可学习图像特征的空间上下文后再预测 depth(59)+context(64)。
- 注意使用 out-of-place ReLU（`inplace=False`），避免修改共享输入特征。

**r5.py：lateral 后 3×3 残差卷积**（修改 `necks/fpn.py`，新增可选参数）

- `CustomFPN` 新增 `use_lateral_res_conv=False`（默认行为不变）。开启后在
  每个 lateral 1×1 卷积后执行 `lat = lat + Conv3x3(ReLU(lat))`
  （256→256，零初始化），初始恒等，增强 lateral 特征的空间邻域表达。
- `init_weights` 中会重新把新增残差卷积置零，避免被 init_cfg 的 Xavier 覆盖。

**r6.py：neck 输出通道 256 → 320**

- `model.img_neck.out_channels=320`，同时 `model.img_view_transformer.in_channels=320`
  （`depth_net` 变为 Conv1×1 320→108，输出深度/几何完全不变）。
- 其余模块（backbone、view transformer 后段、BEV encoder、det/occ 头）与 r1 一致。
- 初始化采用零填充：lateral 1×1 的旧 256 输出通道放到新 320 通道前 256，
  fpn conv 旧 [256,256] 放到 [320,320] 左上角，`depth_net` 旧输入 256 通道
  放到 320 输入通道前 256，新增通道权重/bias 全部为 0，因此初始 forward
  与 r1 数值等价（只增加 64 个恒为 0 的通道，训练中学习）。
- 注意：widen neck 会增加图像 neck 计算量，速度/编译友好性需后续导出/实测确认。

**r7.py：LiDAR 深度监督（训练专用）**

- `BEVDetDetOcc` 新增 `depth_loss_weight`（默认 0，关闭）；r7 设为 `0.05`（与官方 FlashOcc 一致）。
  `forward_train` 额外计算：
  `loss_depth = get_depth_loss(gt_depth, depth) * depth_loss_weight`，
  其中 `get_depth_loss` 复用 BEVDepth 的实现（`get_downsampled_gt_depth` 把
  每像素 LiDAR 深度按 16×16 下采样取最近深度，按 `grid_config` 59 个
  深度 bin 编码 one-hot，对 `depth_net` 的 softmax 深度概率做 masked BCE，
  只统计有 LiDAR 深度的像素），仅在训练阶段计算，不改变推理/导出计算图。
- `train_pipeline` 在 `BEVAug` 后增加 `LoadPointsFromFile`（5 维 LiDAR 点）
  + `PointToMultiViewDepth(downsample=1, grid_config=grid_config)`，
  `Collect3D` 增加 `'gt_depth'`；`gt_depth` 形状为 `[6, 256, 704]`，collate
  后为 `[B, 6, 256, 704]`。
- 模型结构/权重与 r1 完全相同，默认从 r1 最终权重 warm-start（`ckpts/ep1_r1_to_r7.pth`，
  由工具从 r1 ckpt 复制得到）；也可直接 `load_from` r1 的 `epoch_20.pth`。
  训练计划已从 5 epoch 延长为 **10 epoch，lr=2e-4，step=[8]**（第 9~10 epoch 降为 0.1x）。
- **旧 r7 epoch_5 说明**：2026-12-24 第一次 r7 训练（目录 `work_dirs/ep1/ep1_r7`）用的是
  旧版 `depth_loss_weight=1.0` + softmax 概率 BCE，`loss_depth≈2.05` 占总 loss 70%，
  验证 mAP 反而下降 1.88；该 checkpoint 已受旧深度权重影响，**不建议直接 resume**。
  当前代码/配置已修正为 `0.05` + raw logits 交叉熵，建议从 r1 权重重新训练 10 epoch。
  深度 loss 权重 `model.depth_loss_weight` 可按训练情况调整。官方参考：
  BEVDepth (`configs/bevdet/bevdet-r50-4d-depth-cbgs.py`) 默认
  `loss_depth_weight=3.0`，但检测 loss 权重也放大 6 倍（cls=6.0/bbox=1.5）
  且使用 ASPP DepthNet 从零训练；官方 FlashOcc/多任务配置
  (`configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e.py`) 用
  `loss_depth_weight=0.05`。r7 最初取 1.0 时 `loss_depth≈2.0`，占联合总
  loss 约 70%，验证 mAP 下降 1.88 个点；现已改为 0.05 与 FlashOcc 对齐，
  需重新训练验证。

**r8.py：恢复 BEV 旋转/缩放增广的联合训练（修改 `loading.py` 的 `BEVAug`，仅数据增广）**

- 背景：r1 为匹配占用体素 GT 关掉了 BEV 旋转/缩放（只保留翻转），导致检测
  mAP 平台期低于官方 BEVDet（官方使用 rot ±22.5°、scale 0.95~1.05）。r8 在
  `BEVAug` 中补齐占用体素标签的同款变换，使检测和占用可以一起开启完整 BEV 增广。
- 实现（`mmdet3d/datasets/pipelines/loading.py`）：
  - `BEVAug.__init__` 新增 `occ_rot_scale=False, occ_crop_size=128,
    occ_voxel_size=0.4`，默认 `False` 时保持 r1~r7 的“只翻转”路径完全不变；
  - 开启 `occ_rot_scale=True` 后，`voxel_semantics / mask_lidar / mask_camera`
    全部按 bda 逆映射做最近邻 XY 重采样（`p = R^-1 (q - t)`），z 高度索引不变；
    映射到原始 GT 范围外时语义填 `255`（ignore_index）、mask 置 0；
  - 坐标约定（经 LiDAR 点投影校验）：occupancy GT 原始数组 `(200,200,16)`
    覆盖 ±40m@0.4m，`axis0 = ego x`、`axis1 = ego y`、`axis2 = z`；网格索引
    `i` 的格心为 `(i + 0.5 - N/2) * 0.4m`。先对完整 200×200 GT 做逆映射再
    在增强坐标系中心裁剪 128×128（±25.6m），避免先裁剪导致旋转后从中心外
    进入视野的区域丢失；
  - 纯翻转时新实现与旧 `[::-1]` 逐元素完全等价；旋转/缩放时与检测框/点云的
    `bda` 几何严格一致（详细推导和测试见第 8 节）。
- 配置：`bda_aug_conf` 为 `rot_lim=(-22.5, 22.5)`、`scale_lim=(0.95, 1.05)`、
  `flip_dx/flip_dy=0.5`；`train_pipeline` 使用完整 GT
  `LoadOccGTFromFile(crop_size=None)` + `BEVAug(..., occ_rot_scale=True,
  occ_crop_size=128, occ_voxel_size=0.4)`，输出仍为 `128×128×16`，后续
  loss/模型/导出接口与 r1 完全一致。
- 初始化与训练：模型结构、损失（det+occ）、CBGS 均与 r1 相同；默认从 r1
  最终权重 warm-start 微调 **10 epoch，lr=2e-4，step=[8]**（第 9~10 epoch 学习率
  降为 0.1x），初始化权重 `ckpts/ep1_r1_to_r8.pth`。已有 5 epoch 结果可用
  `--resume-from .../epoch_5.pth` 继续训练剩余 5 epoch。r8 只改训练数据增广，推理图
  与 r1 相同，后续导出/编译/板端部署直接沿用 r1 流程加载 r8 权重即可。

**r9_class_weight.py：仅增加稀有类 class_weight（训练专用）**

- 相对 r1 只改 `model.pts_bbox_head.class_weight`（与 ep3/r0_static、ep4/r0_static 相同）：
  `[0.8, 1.0, 2.0, 0.8, 1.8, 0.8, 1.2, 1.5, 1.0, 0.8]`，对应类别优先级
  car/truck/construction_vehicle/bus/trailer/barrier/motorcycle/bicycle/pedestrian/traffic_cone。
- 不改变模型结构、BEV 增广（仍只翻转）、CBGS、det/occ loss、`depth_loss_weight=0`，
  推理图与 r1 完全一致；用于单独验证 class_weight 对稀有类 AP / 总 mAP 的贡献。
- 初始化：从 r1 最终权重 warm-start（`ckpts/ep1_r1_to_r9.pth`，结构同 r1）；
  训练计划 **10 epoch，lr=2e-4，step=[8]**。

### 7.2 初始化权重生成与训练命令（从 r1 最终训练结果 warm-start）

**推荐做法：r2~r9 都直接从 r1 训练完成后的最终 checkpoint warm-start 微调**，
不需要再从两个 ONNX 的初始化权重重新训 20 个 epoch。r1 的最终权重已经过
20 epoch（det+occ 联合）训练，把它作为基座可以：

- r3/r4/r5 新增的残差分支零初始化，初始 forward 与 r1 完全一致，直接从 r1
  权重继续微调（默认 5 epoch）；
- r6 的 320 通道结构由工具把 r1 权重零填充嵌入，初始 forward 与 r1 等价；
- r2 的残差 BiFPN：主路径 `lateral_convs` / `fpn_convs.0` 直接复制 r1
  权重，BiFPN 分支节点使用默认初始化，`out_proj` 零初始化，初始 forward
  与 r1 逐位一致；
- r7 结构不变，直接复制 r1 权重后加深度监督继续微调；
- r8 结构不变，直接复制 r1 权重（176 keys 全部同名同形状），在开启完整
  BEV 旋转/缩放增广的数据上继续联合微调；
- r9 结构不变，直接复制 r1 权重，仅开启稀有类 class_weight 继续微调。

r1 训练完成后（当前仍在训练），按下面命令生成各变体的 warm-start 权重
（`--base-ckpt` 指向 r1 最终 checkpoint，可用 `work_dirs/ep1_r1/epoch_20.pth`
或 `work_dirs/ep1_r1/latest.pth`）：

```bash
# r1 训练完成后执行（当前实际路径 work_dirs/ep1/ep1_r1/epoch_20.pth）
R1_CKPT=work_dirs/ep1/ep1_r1/epoch_20.pth
python tools/build_ep1_variant_ckpt.py configs/ep1/r7.py \
    --base-ckpt $R1_CKPT --out ckpts/ep1_r1_to_r7.pth
python tools/build_ep1_variant_ckpt.py configs/ep1/r8.py \
    --base-ckpt $R1_CKPT --out ckpts/ep1_r1_to_r8.pth
python tools/build_ep1_variant_ckpt.py configs/ep1/r9_class_weight.py \
    --base-ckpt $R1_CKPT --out ckpts/ep1_r1_to_r9.pth
```

> 说明：工具默认基座仍是 `ckpts/ep1_onnx_init.pth`（从两个 ONNX 初始化），
> 但现在各配置的 `load_from` 默认指向 `ckpts/ep1_r1_to_rX.pth`。
> 如果要做“从 ONNX 权重从头训 20 epoch”的对照，可先用
> `--base-ckpt ckpts/ep1_onnx_init.pth --out ckpts/ep1_init_rX.pth` 生成，
> 把配置里的 `load_from` 改回 `ckpts/ep1_init_rX.pth`，并注释掉配置末尾的
> `runner = ... max_epochs=5` 与 `lr_config = dict(step=[4])` 覆盖（恢复 r1 的
> 20 epoch 训练计划）。服务器上已有旧的 `ckpts/ep1_init_r2.pth`~`r6.pth`。

微调训练计划（各配置末尾已默认设置）：

```python
# r7 / r8 / r9 从 r1 最终权重微调：10 个 epoch，lr=2e-4，step=[8]，
# 第 9~10 epoch 学习率降为 0.1x（r2~r6 仍保留原 5 epoch 设置）
runner = dict(type='EpochBasedRunner', max_epochs=10)
lr_config = dict(step=[8])
# 其余超参继承 r1：AdamW lr=2e-4、warmup 200、CBGS、samples_per_gpu=16（4 卡）
```

5 个 epoch × 约 1931 iters/epoch ≈ 3.5 小时/配置（r1 从 ONNX 从头 20 epoch
约 14~15 小时）；如需更短可把 `max_epochs` 改成 3，`step` 改成 `[2]`。
注意做消融对比时，建议把 r1 也从同一 `epoch_20.pth` 继续微调 5 epoch 作为
同等训练预算的对照，或与 r1 的 20 epoch 结果直接比较。

训练示例（与 r1 训练共用数据即可，r1 当前训练不需要停止；需等 r1 完成并
生成对应 warm-start ckpt 后再启动）：

```bash
# r2 BiFPN
bash tools/dist_train.sh configs/ep1/r2.py 4 --work-dir work_dirs/ep1_r2
# r3 任务 adapter
bash tools/dist_train.sh configs/ep1/r3.py 4 --work-dir work_dirs/ep1_r3
# r4 depth 3x3 残差
bash tools/dist_train.sh configs/ep1/r4.py 4 --work-dir work_dirs/ep1_r4
# r5 lateral 3x3 残差
bash tools/dist_train.sh configs/ep1/r5.py 4 --work-dir work_dirs/ep1_r5
# r6 neck 320 通道
bash tools/dist_train.sh configs/ep1/r6.py 4 --work-dir work_dirs/ep1_r6
# r7 深度监督（推荐用修正后的 0.05 配置从 r1 权重重训 10 epoch）
bash tools/dist_train.sh configs/ep1/r7.py 4 --work-dir work_dirs/ep1/ep1_r7_v2
# r8 旋转/缩放增广联合训练（已有 epoch_5 可续训，见下）
bash tools/dist_train.sh configs/ep1/r8.py 4 \
    --work-dir work_dirs/ep1/ep1_r8 \
    --resume-from work_dirs/ep1/ep1_r8/epoch_5.pth
# r9 仅 class_weight
bash tools/dist_train.sh configs/ep1/r9_class_weight.py 4 \
    --work-dir work_dirs/ep1/ep1_r9
```

> 说明：服务器上 `ckpts/ep1_r1_to_r8.pth` 已从 r1 `epoch_20.pth` 生成；
> r8 未加入当前正在运行的 r2~r7 自动队列，需要单独启动上面的命令（或等队列
> 结束后再跑）。r8 的模型/推理图与 r1 完全相同，只改变训练时的增广。

### 7.3 已验证结果（CPU，FP32）

- 所有配置可被 mmcv `Config.fromfile` 正确继承解析并 `build_model` 成功；
- r2~r6 变体初始化权重经 `model.init_weights()` + `load_checkpoint` 成功加载，
  零初始化项均为 0，r6 嵌入检查（前 256 通道/输入与基础一致、新增通道为 0）
  通过；r8（结构与 r1 相同）176 keys 全部复制，strict load 通过；
- 初始 forward_dummy 与 r1 对比（同一随机输入 B=1、6 相机）：

  | 配置 | 输出与 r1 maxdiff | 说明 |
  | --- | --- | --- |
  | r3 | 0.0 | adapter 恒等，逐位一致 |
  | r4 | 0.0 | depth 残差恒等，逐位一致 |
  | r5 | 0.0 | lateral 残差恒等，逐位一致 |
  | r6 | 5.7e-6 | 多 64 个零通道导致的卷积累加顺序差异 |
  | r2 | 0.0 | 残差 BiFPN 改造后 `out_proj` 零初始化，初始与 r1 逐位一致 |
  | r8 | 0.0 | 结构与权重同 r1，仅训练增广不同，初始/推理完全一致 |
- r7：真实训练集单个样本 pipeline 正常输出 `gt_depth [6,256,704]`
  （样本内约 1.57 万非零像素），collate 后 `[B,6,256,704]`；合成的
  depth softmax 与 gt_depth 调用 `get_depth_loss` 返回有限标量。
- r8：完整 200×200 GT 输入下输出 `voxel_semantics/mask_lidar/mask_camera`
  均为 `(128,128,16)`；identity/水平翻转/垂直翻转/双向翻转到新重采样结果与
  旧 `[::-1]` 实现逐元素完全一致；旋转/缩放合成单点标记精确落到 `q=R p`
  对应网格；真实增强样本中检测框中心附近 occ 类别对齐；含 255 ignore 标签
  的 occ loss 计算正常（详见第 8 节）。


### 7.4 r2 首轮训练问题记录与修复

第一轮自动队列（2026-12-23）中 r2（旧版纯 BiFPN 替换）训练了 5 个 epoch，
但日志显示完全没有收敛：

- r1 从 ONNX 初始化 20 epoch 最终 train loss 平均约 0.95（heatmap ≈0.46）；
- 旧 r2 第一轮 epoch 平均 loss ≈5.27（heatmap 3.69、occ 0.58），第 2 轮降到
  4.75 后第 2~5 轮一直卡在 4.73 左右；同时参数量几乎没怎么更新
  （fusion weights 仍 ≈0.98~0.99，节点卷积均值几乎不变）。

原因不是单纯训练太短，而是旧版 BiFPN 的初始化和节点堆叠方式有问题：

- 旧工具把 r1 训练好的 `fpn_convs.0`（3×3，256→256）权重 ×2 复制到全部
  6 个串行 BiFPN 节点，并加了 ReLU。该权重原本只为“单次卷积”训练，
  重复复合后激活被指数级放大；
- 实测同一输入下 neck 特征：r1 absmax 21.4 / std 3.22 / 零值比例 0；
  旧 r2 初始化时 absmax 453 / mean 39.6 / std 65.0 / ReLU 零值比例 53%，
  heatmap logits 达到 ±2005；训练 5 epoch 后 neck 特征仍 absmax 548 /
  std 59，检测头只能收缩到近似全背景预测，loss 自然卡死。

修复方案（已更新 `bifpn_neck.py`、`tools/build_ep1_variant_ckpt.py`、
`configs/ep1/r2.py` 并重新生成 `ckpts/ep1_r1_to_r2.pth`）：

- 保留原 CustomFPN 主路径，BiFPN 分支以零初始化 1×1 `out_proj` 残差接入，
  初始 forward 与 r1 逐位一致（maxdiff 0.0），neck 特征 std 恢复为 3.21；
- 分支节点卷积不再复制旧 fpn 权重，使用默认 Kaiming 初始化，融合权重
  `[1, 1]`，提升训练稳定性；
- `tools/retrain_r2_fixed.sh` 会自动等待 r2~r7 队列全部结束后，归档旧
  `work_dirs/ep1_r2`（→ `work_dirs/ep1_r2_badinit_<时间戳>`）并重训修复后的
  r2 到 `work_dirs/ep1_r2`，日志在 `work_dirs/ep1_r2_retrain.log`。

## 8. r8 旋转/缩放增广实现细节与验证

### 8.1 occupancy GT 坐标约定

- `gts` 中 `labels.npz` 的 `semantics / mask_lidar / mask_camera` 形状为
  `(200, 200, 16)`，XY 体素 0.4m，覆盖 `[-40m, 40m] × [-40m, 40m]`；
- 经 LiDAR 点投影校验（`mask_lidar` 命中率），数组轴约定为：
  `axis0 = ego x`（向前），`axis1 = ego y`（向左），`axis2 = z`；
  网格索引 `i` 的格心坐标为 `(i + 0.5 - N/2) * 0.4m`（`N=200`）；
- 共享 BEV 特征为 128×128@0.8m（±51.2m），occ 分支中心裁 64×64（±25.6m）
  双线性上采样到 128×128 后送入 `BEVOCCHead2D`；对应 occ GT 中心裁剪
  `[36:164]` 得到 128×128@0.4m（±25.6m），其格心坐标与原始完整网格一致
  （即 `(j + 0.5 - 64) * 0.4m`）。

### 8.2 BEVAug 的 occ 体素重采样实现（`loading.py`）

`BEVAug` 新增参数（默认关闭，保持 r1~r7 原有“只翻转”分支完全不变）：

```python
BEVAug(bda_aug_conf, classes, is_train=True,
       occ_rot_scale=False, occ_crop_size=128, occ_voxel_size=0.4)
```

开启 `occ_rot_scale=True` 时（r8 配置）：

- 检测框与点云的 bda 为 `q = R @ p + t`，其中 `R = bda_rot[:2, :2]` 包含
  旋转、缩放、翻转，`t = tran_bda[:2]`；视图变换器同样把点云按该 bda 投影，
  因此增强后的 BEV 特征位于 `q` 坐标系；
- 对增强后在中心裁剪范围内的每个目标格心 `q`，用逆映射
  `p = R^-1 (q - t)` 回到原始 ego 坐标，再在完整 200×200 GT 上取最近邻：
  `old_index = floor(p / 0.4 + N / 2)`；按 `(X, Y, Z)` 展平索引
  `ix * N + iy` 一次性 gather 三个数组（Z 方向不旋转不缩放，保持高度索引）；
- 先对完整 200×200 GT 逆映射再中心裁剪 128×128，保证旋转后从 ±25.6m 外
  进入中心视野的区域仍能取到正确标签（不会把原 GT 提前裁剪造成错标）；
- 映射到完整 ±40m 范围外的体素（r8 默认 rot ±22.5°、scale 0.95~1.05 时
  理论上不会出现）语义填 `255`（`ignore_index`）、`mask_lidar/mask_camera`
  置 0；支持 `tran_bda` 平移；
- 纯翻转（`rot=0, scale=1, flip_dx/flip_dy`）时，该逆映射结果与旧实现
  `[::-1]` / `[:, ::-1]` 逐元素完全一致。

r8 的 `train_pipeline` 顺序：

```python
LoadOccGTFromFile(crop_size=None)          # 加载完整 200x200x16
BEVAug(bda_aug_conf=..., occ_rot_scale=True,
       occ_crop_size=128, occ_voxel_size=0.4)  # 变换 + 中心裁剪 128x128x16
```

`bda_aug_conf` 为 `rot_lim=(-22.5, 22.5)`、`scale_lim=(0.95, 1.05)`、
`flip_dx_ratio=0.5`、`flip_dy_ratio=0.5`。其余 pipeline
（LoadAnnotations / ObjectRangeFilter / CBGS 等）、模型结构、loss、导出接口
与 r1 完全一致。

### 8.3 r8 配置、初始化权重与训练/验证命令

- 配置：`configs/ep1/r8.py`（`_base_ = ['./r1.py']`）；
- 初始化权重：`ckpts/ep1_r1_to_r8.pth`（由
  `tools/build_ep1_variant_ckpt.py configs/ep1/r8.py --base-ckpt
  work_dirs/ep1_r1/epoch_20.pth --out ckpts/ep1_r1_to_r8.pth` 生成，
  176 keys 全部同名同形状复制，strict load 通过）；服务器上已生成；
- 训练计划：**10 epoch，lr=2e-4，step=[8]**（第 9~10 epoch 降为 2e-5）。
  已有旧 5 epoch 结果（`work_dirs/ep1/ep1_r8/epoch_5.pth`）可加
  `--resume-from work_dirs/ep1/ep1_r8/epoch_5.pth` 接着训练剩余 5 epoch；
  也可修改 `max_epochs`/`step` 做更长训练。

```bash
# 训练（4 卡，bevdet 环境；已有 epoch_5 时续训到 10 epoch）
bash tools/dist_train.sh configs/ep1/r8.py 4 \
    --work-dir work_dirs/ep1/ep1_r8 \
    --resume-from work_dirs/ep1/ep1_r8/epoch_5.pth

# 验证（检测 mAP/NDS + occ mIoU，命令同 r1）
python ep1_tools/validate_ckpt.py configs/ep1/r8.py \
    work_dirs/ep1/ep1_r8/epoch_10_ema.pth val/ep1_r8/
```

> r8 只改变训练数据增广，不改变模型结构和推理计算图；推理/导出/编译/板端
> 部署直接沿用 r1 流程加载 r8 权重即可，无需修改部署侧模型接口。

### 8.4 验证记录

- `Config.fromfile('configs/ep1/r8.py')` 继承解析正常：train pipeline 的
  `LoadOccGTFromFile` 为完整 GT、`BEVAug` 为 `occ_rot_scale=True`；
  r1 配置的 `BEVAug` 参数不变；
- 真实样本完整 GT 上，identity / flip_dx / flip_dy / 双向翻转四种情况，新
  `_transform_occ_voxels` 输出与旧 `[::-1]` 结果逐元素 max error 均为 0，
  输出 shape `(128,128,16)`、dtype `uint8`；
- 合成单点标记测试（源网格单个 car/非空体素）：
  - rot 90°、scale 1.0 → 输出格 `(55,69)`；
  - rot 30°、scale 1.0 → `(64,74)`；
  - rot -22.5°、scale 1.05 → `(72,70)`；
  - rot 15°、scale 0.95 → `(66,73)`；
  均与 `q = R @ p` 的目标格心/索引完全一致；
- 真实增强样本（含随机旋转/缩放/翻转）中，变换后的检测框中心附近 27/27
  个框都能在对应位置的 occ 类别中找到匹配类别，确认检测框/特征/occ GT
  三者几何一致；
- `voxel_semantics` 含 `255` ignore 标签且对应 mask=0 时，`BEVOCCHead2D.loss`
  正常返回有限 loss；
- r8 数据集单样本 pipeline 耗时约 0.4s，输出 `voxel_semantics/mask_lidar/
  mask_camera` 均为 `(128,128,16)`；r1 数据集 pipeline 输出仍为
  `(128,128,16)`，旧行为未受影响；
- `ckpts/ep1_r1_to_r8.pth` strict load 通过；r8 模型结构与 r1 完全一致，
  初始/推理 forward 与 r1 相同。

> 后续 ep3 时序模型若也要开启旋转/缩放，只需把 ep3 的 `bda_aug_conf` 改为
> r8 参数，并将 `LoadOccGTFromFile` 改为 `crop_size=None`、`BEVAug` 增加
> `occ_rot_scale=True, occ_crop_size=128, occ_voxel_size=0.4`；时序 warp
> 公式 `M = G @ T @ G^-1` 已通用支持 bda 中的旋转/缩放/翻转。
