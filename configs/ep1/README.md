# ep1：BEVDet(det) + FlashOCC(occ) 单帧联合模型（r1.py 基线 + r2~r7 改进变体）

本目录把两个优化后的 ONNX 合并成一个训练配置：

- `bevdet-efficientnetHz-cbgs-relu6.onnx`
- `flashocc_opt.onnx`

目标模型单输入（`img [B*6, 3, 256, 704]`）同时输出 6 个检测图和 1 个 18 类占用预测，
共享 **EfficientNetB0HZ backbone + CustomFPN + LSS view transformer + BEV encoder**。

目录内训练配置：`r1.py` 为基线；`r2.py`~`r7.py` 为在 r1 基础上每次只改一处的
精度改进消融配置（详见第 7 节）。

| 文件 | 说明 |
| --- | --- |
| `r1.py` | 基线：`LSSViewTransformerOnnx` + PyTorch 标准算子 pooling（与 ONNX 一致：Gather→Mul→CumSum→Gather→Sub/Concat→ScatterND），与部署/导出对齐、编译友好 |
| `r2.py` | 图像 neck 换残差式 `BiFPNNeck`（保留原 FPN 主路径 + 零初始化 BiFPN 双向融合分支） |
| `r3.py` | det / occ 分支各加 1 个轻量 3×3 Conv 残差 adapter |
| `r4.py` | view transformer `depth_net` 前加 3×3 Conv(256→256) 残差块 |
| `r5.py` | 图像 neck 的 lateral 1×1 后加 3×3 Conv 残差 |
| `r6.py` | 图像 neck `out_channels` 256→320（`depth_net` 输入通道同步 320） |
| `r7.py` | 增加 LiDAR 深度监督 BCE（仅训练 loss，不改推理结构） |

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
- **实测结论**：r1 优化前慢在 `cumsum(dim=0)`（B=8 时 pooling 前向+反向
  ~400ms），优化后降到 ~64ms。4 卡 DDP 实测（含 EMA 与 grad clip 稳态
  timing，4×vGPU-32GB）：

  | 配置 | 单卡 batch | 单步耗时 | 总吞吐 | torch 峰值显存 | 备注 |
  | --- | --- | --- | --- | --- | --- |
  | r1（优化前） | 8 | 1.055s | 30.3 samples/s | 11.1GB | 原实现 cumsum(dim=0) 很慢 |
  | r1（优化前） | 16 | 2.115s | 30.3 samples/s | 21.8GB | 增大 batch 无收益 |
  | r1（优化后） | 8 | 0.799s | 40.1 samples/s | 11.3GB | pooling fwd+bwd 400→64ms |
  | **r1（优化后）** | **16** | **1.426s** | **44.9 samples/s** | **22.0GB** | **当前默认配置** |

  一个 epoch ≈ 1931 iters，约 46 分钟/epoch（20 epochs ≈ 15.3h）；实际训练
  稳态单步约 1.2s（约 52 samples/s）。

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
- **BEV 数据增广**：`bda_aug_conf` 关闭旋转/缩放（`rot_lim=(0, 0)`、`scale_lim=(1, 1)`），
  只保留 `flip_dx/flip_dy=0.5` 和图像增广（`PrepareImageInputs` 的 resize/rot/flip）。
  原因：占用 GT 是 3D 体素标签，`BEVAug` 只能正确翻转它，无法跟随 BEV 旋转/缩放；
  FlashOCC 官方优化配置也是同样做法。若强行开启 rot/scale 会导致 occ 监督错位。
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
- **导出 ONNX**：`ep1_tools/export_onnx.py`（说明：`ep1_tools/README_export.md`）。
  `python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx`
  输入 `img [6,3,256,704]` + 3 个动态几何索引输入（`ranks_depth/ends/rank_starts`），
  输出 6 个检测头 + `occ [1,288,128,128]`（occ 分支含中心 64×64 裁剪 + 双线性上采样 128×128）；静态 shape、193 个算子全部 LQ560ProV200 NPU Supported；默认 `N_CAP=184320 / V_CAP=13312`；occ 图内 ArgMax 压缩为 int32 `[1,16,128,128]` 标签输出。
  `onnx/r1.onnx` 只放模型文件；校验记录写 `val/r1/export_r1.txt`；校准/帧数据由脚本直接写入
  `../Compilation/data/model/BEVDet/r1.onnx`、`../Compilation/data/BEVDet/calibration/` 与 `frames/`。
- **编译部署**：`/home/fjm/tong/Compilation/app/BEVDet`（参考官方
  `app/vision_bev/mod/bevdet`、`app/vision_occ/flashocc`、`app/sparse`）。
  OMG 编译生成 `tmp_models/BEVDet.ortm`；`bash 05_inference.sh` 在 `results/r1/<UTC>_perf_<rand>/summary.txt` 归档单核估算与 `PC process wall time`（新 r1：约 4.3 s PC 墙钟，16.56 fps / 约 60.40 ms/帧；结果按模型版本分目录，后续 r2/r3 分别归档到 `results/r2/`、`results/r3/`）；
  C++ 检测/占用解码 + OpenCV 可视化程序 `sample_bevdet_occ`。
  （`data/BEVDet/calibration/dataset.txt` 与 `app/BEVDet/input_cfg.yml` 由 `02_preprocess.sh`/`00_init.sh` 生成。）

## 7. 精度改进变体配置（r2 ~ r7）

> 所有变体都在 `r1.py` 基础上**只改一处**（`_base_ = ['./r1.py']`），
> 所有变体继承 r1 的新几何：BEVDet 全范围 `±51.2m / 0.8m`（128×128）、
> depth 59 bins，occ 从共享 BEV 中心裁 `±25.6m` 再上采样 128×128；
> 保留 CBGS；按约定暂不做 occ loss 增强/数据增广改动。
> 新增结构全部保持**无 BN + 标准算子**（Conv/ReLU/Add/Mul/Resize/MaxPool），
> 对 NPU 编译/导出友好。

| 配置 | 改动部位 | 改动内容 | 可变参数 | 参数量 | 初始化权重 |
| --- | --- | --- | --- | --- | --- |
| `r1.py` | — | 基线（ONNX 对齐标准算子 pooling） | — | 18.27M | `ckpts/ep1_onnx_init.pth` |
| `r2.py` | 图像 neck | `CustomFPN` → 残差式 `BiFPNNeck`（原 FPN 主路径 + 零初始化 BiFPN 双向融合分支，重复 2 次） | `num_repeats`、`out_channels` | 21.88M | `ckpts/ep1_r1_to_r2.pth` |
| `r3.py` | det / occ 任务分支 | BEV 特征后各加 1 个零初始化 3×3 Conv 残差 adapter | `channels` | 18.57M | `ckpts/ep1_r1_to_r3.pth` |
| `r4.py` | view transformer | `depth_net` 前加 1 个零初始化 3×3 Conv(256→256) 残差块 | — | 18.86M | `ckpts/ep1_r1_to_r4.pth` |
| `r5.py` | 图像 neck | 每个 lateral 1×1 卷积后加 1 个零初始化 3×3 Conv 残差 | — | 19.45M | `ckpts/ep1_r1_to_r5.pth` |
| `r6.py` | 图像 neck + view transformer | `img_neck.out_channels` 256→320，`depth_net` 输入通道 256→320 | `out_channels` | 18.70M | `ckpts/ep1_r1_to_r6.pth` |
| `r7.py` | 训练（仅 loss） | 增加 LiDAR 深度监督 BCE（`depth_loss_weight=1.0`） | `depth_loss_weight` | 18.27M | `ckpts/ep1_r1_to_r7.pth` |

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

- `BEVDetDetOcc` 新增 `depth_loss_weight`（默认 0，关闭）；r7 设为 `1.0`。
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
  深度 loss 权重 `model.depth_loss_weight` 可按训练情况调整（BEVDepth 默认
  loss_depth_weight=3.0，这里初始取 1.0 做消融）。

### 7.2 初始化权重生成与训练命令（从 r1 最终训练结果 warm-start）

**推荐做法：r2~r7 都直接从 r1 训练完成后的最终 checkpoint warm-start 微调**，
不需要再从两个 ONNX 的初始化权重重新训 20 个 epoch。r1 的最终权重已经过
20 epoch（det+occ 联合）训练，把它作为基座可以：

- r3/r4/r5 新增的残差分支零初始化，初始 forward 与 r1 完全一致，直接从 r1
  权重继续微调（默认 5 epoch）；
- r6 的 320 通道结构由工具把 r1 权重零填充嵌入，初始 forward 与 r1 等价；
- r2 的残差 BiFPN：主路径 `lateral_convs` / `fpn_convs.0` 直接复制 r1
  权重，BiFPN 分支节点使用默认初始化，`out_proj` 零初始化，初始 forward
  与 r1 逐位一致；
- r7 结构不变，直接复制 r1 权重后加深度监督继续微调。

r1 训练完成后（当前仍在训练），按下面命令生成各变体的 warm-start 权重
（`--base-ckpt` 指向 r1 最终 checkpoint，可用 `work_dirs/ep1_r1/epoch_20.pth`
或 `work_dirs/ep1_r1/latest.pth`）：

```bash
# r1 训练完成后执行（示例用 epoch_20.pth，优先可用 latest.pth）
R1_CKPT=work_dirs/ep1_r1/epoch_20.pth
for i in 2 3 4 5 6 7; do
  python tools/build_ep1_variant_ckpt.py configs/ep1/r$i.py \
      --base-ckpt $R1_CKPT --out ckpts/ep1_r1_to_r$i.pth
done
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
# 从 r1 最终权重微调：默认 5 个 epoch，第 5 个 epoch 学习率降为 0.1x
runner = dict(type='EpochBasedRunner', max_epochs=5)
lr_config = dict(step=[4])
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
# r7 深度监督
bash tools/dist_train.sh configs/ep1/r7.py 4 --work-dir work_dirs/ep1_r7
```

### 7.3 已验证结果（CPU，FP32）

- 所有配置可被 mmcv `Config.fromfile` 正确继承解析并 `build_model` 成功；
- r2~r6 变体初始化权重经 `model.init_weights()` + `load_checkpoint` 成功加载，
  零初始化项均为 0，r6 嵌入检查（前 256 通道/输入与基础一致、新增通道为 0）
  通过；
- 初始 forward_dummy 与 r1 对比（同一随机输入 B=1、6 相机）：

  | 配置 | 输出与 r1 maxdiff | 说明 |
  | --- | --- | --- |
  | r3 | 0.0 | adapter 恒等，逐位一致 |
  | r4 | 0.0 | depth 残差恒等，逐位一致 |
  | r5 | 0.0 | lateral 残差恒等，逐位一致 |
  | r6 | 5.7e-6 | 多 64 个零通道导致的卷积累加顺序差异 |
  | r2 | 0.0 | 残差 BiFPN 改造后 `out_proj` 零初始化，初始与 r1 逐位一致 |
- r7：真实训练集单个样本 pipeline 正常输出 `gt_depth [6,256,704]`
  （样本内约 1.57 万非零像素），collate 后 `[B,6,256,704]`；合成的
  depth softmax 与 gt_depth 调用 `get_depth_loss` 返回有限标量。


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
