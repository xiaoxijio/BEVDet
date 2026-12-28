# ep3：MobileNetV4 + 强增广 + bev_encoder 后共享 BEV 递归时序融合

目标：在 LQ560V200 上把检测 mAP 推向 37、occ mIoU 推向 35，同时保持
部署推理 <100ms（板端）。注意这是目标而非保证——最终指标取决于完整训练
轮数和调参；本目录先给出完整可训练实现、初始化权重和消融配置。

## 0. 我的判断：先跑单帧强基线，时序融合作为可选增强

从证据看，BEVDet4D 主要提升 NDS/速度，mAP 基本不涨（官方 config 实际
val：BEVDet-R50-CBGS 30.85/39.41 -> 4D 31.57/44.85，mAP 仅 +0.7）；
而且递归融合 3 帧训练成本 ~3x、还有截断历史与部署长历史的轻微差异。
要冲 mAP 37 / mIoU 35，优先级应该是：

1. **新 backbone + 强增广 + 检测头/稀有类 + 训练轮数**（`r0_static.py`）；
2. 单帧基础上再用 `r1/r2` 做时序微调/对比（验证 NDS/速度与 mAP 影响）；
3. 如果时序有用，再试 `r4_flow.py` 的可学习运动补偿；否则不必强行用递归融合。

`r0_static.py` 是我建议首先训练的主配置（无时序，单帧训练快 3 倍）；
`r1/r2/r3/r4_flow` 用于时序/检测头/深度监督/flow 消融。

## 1. 相对 ep1/ep2 的主要改动

### 1.1 Backbone：MobileNetV4-Conv-Medium（timm 权重）
- 新增 `mmdet3d/models/backbones/mobilenetv4.py`，结构/参数命名与
  `mobilenetv4_conv_medium.e500_r256_in1k` 完全一致，直接加载：
  `ckpts/mobilenetv4_conv_medium.e500_r256_in1k.pth`；
- 输出 stage2 `[160,16,44]`（1/16）与 stage4 `[960,8,22]`（1/32），
  接 `CustomFPN(in_channels=[160,960], out_channels=256, out_ids=[0])`；
- 训练时保留 BN（预训练权重的标准用法）；部署/导出前调用
  `model.img_backbone.fuse_bn()` 可把所有 Conv+BN 折成带 bias 的 Conv，
  推理图无 BN，方便 NPU 编译（已做数值等价校验，误差 ~1e-5）。

### 1.2 时序融合：bev_encoder 后的共享 BEV 递归融合 + 64×64 状态
新增 `BEVSharedTemporalFusion`（`mmdet3d/models/necks/temporal_fusion.py`）：
```text
curr_raw (64ch, 128x128) -> 共享 bev_encoder -> shared_curr (128ch, 128x128)
cur64   = 卷积下采样(shared_curr)                 # 128ch, 64x64
prev64  = 上一帧融合后的 64x64 状态（递归缓存）
aligned64 = Gather 双线性 warp(prev64, ego-motion+bda)
delta64 = gate_fusion(cur64, aligned64)           # 零初始化残差
fused64 = cur64 + mask * delta64                  # 下一帧缓存该 fused64
shared_out = shared_curr + upsample(delta64)      # 残差回填 128x128
```
- 检测/占用头仍使用 128×128 高分辨率共享特征；时序递归状态压缩到
  64×64×128（fp32 约 2MB），warp/融合计算量比 128×128 小约 4 倍；
- **递归状态是上一帧融合后的 `fused64`**（不是单帧 raw BEV）；
- 训练采用 **3 帧截断展开**（t, t-1, t-2）：
  - t-2/t-1 帧 no_grad 前向；
  - `fused_{t-1} = fusion(cur64_{t-1}, warp(cur64_{t-2}))`（detach）；
  - 当前帧 `fused_t = fusion(cur64_t, warp(fused_{t-1}))` 带梯度；
  - 首帧/缺少 t-2 时 mask=0，自动退化；
- 部署推理只需：`shared_curr = bev_encoder(raw_t)` ->
  `shared_out, fused64 = shared_fusion(shared_curr, cache_fused64, warp)`；
  缓存 `fused64` 给下一帧，**不需要重跑上一帧网络**；
- `out_conv` 零初始化，融合初始残差为 0，与单帧模型输出完全等价；
- 导出时序 wrapper 时接口应为：当前帧图像/几何索引 + 缓存的
  `fused64 [1,128,64,64]` + ego-motion/bda（或预计算 warp 矩阵/索引）+
  `has_prev` mask；当前 `ep1_tools/export_onnx.py` 仍是单帧接口，未接时序。

### 1.3 数据增广
- BEV 旋转/缩放/翻转/随机平移：`rot_lim=(-22.5,22.5)`、
  `scale_lim=(0.95,1.05)`、`flip_dx/flip_dy=0.5`、`tran_lim=[0.3,0.3,0]`；
- occ 体素 GT：复用 ep1/r8 的逆映射最近邻重采样
  `LoadOccGTFromFile(crop_size=None)` + `BEVAug(occ_rot_scale=True,
  occ_crop_size=128, occ_voxel_size=0.4)`（完整 200×200 GT 变换后裁剪 128）；
- 图像侧：在原有 resize/rot/flip/crop 外增加 `photo_metric_distortion`
  亮度/对比度/饱和度/色相扰动（`data_config['pmd']`，rate=0.5）；
- 保留 CBGSDataset 类别均衡采样。

### 1.3.1 其他训练/部署优化（本版主动加入）
- **训练前 3 epoch 关闭时序预热**：`SequentialControlHook(temporal_start_epoch=2)`
  前 3 个 epoch 只跑单帧（快速稳定新 backbone/FPN/head，节省约 3x 计算），
  epoch 3 起再打开 3 帧递归；
- **可学习 BEV flow 运动补偿（r4_flow）**：在 64×64 融合状态上用
  `1x1 Conv(256→64)+ReLU+1x1 Conv(64→2)` 预测 2D 像素位移（零初始化，
  初始严格等价 ego-motion warp），用标准 Gather 双线性 warp 对齐运动物体，
  标准 Conv/ReLU/Tanh/Gather 算子可导出编译；
- **GridMask 图像遮挡增广**（r0_static）：`use_grid_mask=True`，仅训练时随机
  遮挡图像网格，提升遮挡/稀有目标鲁棒性，eval/导出自动跳过；
- **初始化迁移工具**：MobileNetV4 预训练 + r1 共享下游（view transformer /
  BEV encoder / head / occ head）同形状复制，降低从零训练成本；
- **深度监督权重校准**：0.05（对齐官方 FlashOcc），
  不再犯 r7 用 1.0 导致 loss_depth 主导联合 loss 的错误。

### 1.4 深度监督
- `depth_loss_weight=0.05`（与官方 FlashOcc 对齐；r7 用 1.0 时
  loss_depth≈2.0 主导联合 loss 导致 mAP 掉 1.88，已确认问题）。

### 1.5 稀有类与检测头
- `CenterHead` 新增 `class_weight`，对 10 类 heatmap focal loss 按类别加权
  （配置：`[0.8,1.0,2.0,0.8,1.8,0.8,1.2,1.5,1.0,0.8]`，loss 内归一化均值为 1），
  提升 construction_vehicle/trailer/truck/bicycle/motorcycle 等稀有类；
- `r2.py` 额外提供轻量 depthwise-separable 检测头（`SeparateHead.use_dw_sep=True`）：
  shared_conv 为 1×1(128→64)+ReLU+DS 残差块，各任务头为 depthwise 3×3 +
  pointwise 1×1 + ReLU + 1×1 输出，128×128 上 3×3 卷积 MACs 降低约 8 倍，
  Det head 参数量约 4.3 万（标准 head 约 30.7 万），全部无 BN/标准算子。

## 2. 配置列表

| 配置 | 检测头 | 深度监督 | 说明 |
| --- | --- | --- | --- |
| `r0_static.py` | 标准 CenterHead（从 r1 复制权重） | 0.05 | **建议先跑**：单帧强基线，MobileNetV4+FPN+强增广+GridMask+类别权重，无时序（训练最快） |
| `r1.py` | 标准 CenterHead（从 r1 复制权重） | 0.05 | 全量时序配置：bev_encoder 后 64×64 共享 BEV 递归融合 + 前 3 epoch 时序关闭预热 |
| `r2.py` | 轻量 depthwise-separable CenterHead | 0.05 | 更快检测头架构（新 head 随机初始化），其余同 r1 |
| `r3.py` | 标准 CenterHead | 0.0 | 关闭深度监督的时序消融 |
| `r4_flow.py` | 轻量 dwsep CenterHead | 0.05 | r2 + 可学习 BEV flow 运动补偿 |
| `r5_iou_rare.py` | 标准 CenterHead | 0.05 | **r1 EMA 微调**：旋转 3D GIoU loss + 稀有类回归/heatmap 加权 + 放宽后处理 topK/score |
| `r6_depth_sweep.py` | 标准 CenterHead | 0.10 | **r1 EMA 微调**：多 sweep LiDAR 稠密深度 GT + depth_pre 3x3 残差块 |
| `r7_temporal2.py` | 标准 CenterHead | 0.05 | **r1 EMA 微调**：简化为 2 帧（current+prev，去掉 prev2/递归），数据 18→12 张图 |
| `r8_fuse128.py` | 标准 CenterHead | 0.05 | **r1 EMA 微调**：继承 r7 2 帧 + 直接在 128×128 做轻量门控残差融合 |

`r0_static/r1/r2/r3/r4_flow` 默认：20 epochs、lr=2e-4、`lr_config step=[16]`、
CBGS、`with_prev=True, with_prev2=True`，初始化来自 `ckpts/ep3_*_init.pth`
（MobileNetV4 预训练 backbone + **ep1/r1** EMA 同形状下游模块，并不是 ep3/r1）。
训练成本约为单帧的 3 倍（t/t-1/t-2 三帧前向 + 18 张图读取）；如资源有限可改小
`max_epochs`（如 12，step=[9]）或减小 `samples_per_gpu`（16 显存不足时改 8）。

`r5~r8` 是**在 ep3/r1 训练完成后的 EMA 权重（work_dirs/ep3_r1/epoch_20_ema.pth）
上微调**的后续实验，默认 10 epochs、lr=1e-4、step=[8]、不关闭时序预热 hook
（`SequentialControlHook` 已移除，`find_unused_parameters=False`），初始化文件为
`ckpts/ep3_r5_init.pth ~ ep3_r8_init.pth`（由 `tools/build_ep3_warmstart_ckpt.py`
从 ep3/r1 EMA 生成，新增层零初始化）。ep3/r1 已经适配了 MobileNetV4/强增广/
深度监督/时序融合，从它继续微调比重新从 ep1/r1 init 更合理，也更省训练时间。

## 3. 初始化权重

`ckpts/ep3_init.pth` / `ckpts/ep3_init_dwsep.pth` 已由工具生成：
- `img_backbone`：MobileNetV4 ImageNet 预训练权重；
- `img_neck`：新通道（160→256,960→256）+ fpn_conv 从 r1 复制（若形状一致）；
- `img_view_transformer` / `img_bev_encoder_*` / `pts_bbox_head`（r1 标准头时）
  / `occ_head`：从 `work_dirs/ep1_r1/epoch_20_ema.pth` 复制同形状权重；
- `shared_temporal_fusion`：新模块随机初始化，`out_conv` 保持零初始化；
- `ep3_init_dwsep.pth` 不复制 r1 检测头（结构不同），dwsep head 使用默认
  Kaiming + heatmap bias=-2.19 初始化。

重新生成命令：
```bash
python tools/build_ep3_init_ckpt.py configs/ep3/r1.py \
    --base-ckpt work_dirs/ep1_r1/epoch_20_ema.pth --out ckpts/ep3_init.pth
python tools/build_ep3_init_ckpt.py configs/ep3/r2.py \
    --base-ckpt work_dirs/ep1_r1/epoch_20_ema.pth --out ckpts/ep3_init_dwsep.pth
# 已额外生成：
# ckpts/ep3_static_init.pth（r0_static）
# ckpts/ep3_init_dwsep_flow.pth（r4_flow）
```

### 3.1 r5~r8 的 warm-start 权重（从 ep3/r1 EMA 微调）

r5~r8 不再从 ep1/r1 初始化，而是基于已经训练好的 ep3/r1 EMA 权重：
```bash
# 默认脚本一般不用重跑；对应 ckpts 已生成在服务器
python tools/build_ep3_warmstart_ckpt.py configs/ep3/r5_iou_rare.py     --base-ckpt work_dirs/ep3_r1/epoch_20_ema.pth --out ckpts/ep3_r5_init.pth
python tools/build_ep3_warmstart_ckpt.py configs/ep3/r6_depth_sweep.py     --base-ckpt work_dirs/ep3_r1/epoch_20_ema.pth --out ckpts/ep3_r6_init.pth
python tools/build_ep3_warmstart_ckpt.py configs/ep3/r7_temporal2.py     --base-ckpt work_dirs/ep3_r1/epoch_20_ema.pth --out ckpts/ep3_r7_init.pth
python tools/build_ep3_warmstart_ckpt.py configs/ep3/r8_fuse128.py     --base-ckpt work_dirs/ep3_r1/epoch_20_ema.pth --out ckpts/ep3_r8_init.pth
```
- r5/r7：544 keys 全部同名同形状复制；
- r6：额外新增 `img_view_transformer.depth_pre.conv.{weight,bias}` 零初始化；
- r8：不再创建 `shared_temporal_fusion.down_dw/down_pw`（拷贝其余 540 keys），新增
  `shared_temporal_fusion.hidden_dw.{weight,bias}` 零初始化。

### 3.2 为什么原有 ep3 配置都是 20 epoch？权重从哪来？

- 原有 `r0~r4` 是**从 ep3 新初始化权重开始训练**的完整 20 epoch 实验：
  MobileNetV4 ImageNet 预训练 backbone +（新建随机 FPN）+ 从 ep1/r1 EMA 复制
  view transformer/BEV encoder/head/occ head；当时还没有 ep3/r1 权重，因此只能
  从 ep1/r1 迁移，20 epoch 是为了让新 backbone/FPN/head 充分收敛并与 r1 公平对比。
- 现在 ep3/r1 已经训练完成（mAP 31.92 / NDS 44.91 / occ mIoU 34.29，已知高于
  r2 的 29.62/42.52/34.67，故后续精度实验建议直接以 r1 的标准头为基线），
  新配置 `r5~r8` 都是 r1 的增量实验（loss/数据/融合改动），从 r1 EMA 微调
  10 epoch 足够，不再从头训 20 轮。

## 4. 训练与验证

```bash
# 建议先跑：单帧强基线（最快验证新 backbone/增广/head/稀有类收益）
bash tools/dist_train.sh configs/ep3/r0_static.py 4 --work-dir work_dirs/ep3_r0_static
# 全量时序配置（标准 head）
bash tools/dist_train.sh configs/ep3/r1.py 4 --work-dir work_dirs/ep3_r1
# 轻量 dwsep head
bash tools/dist_train.sh configs/ep3/r2.py 4 --work-dir work_dirs/ep3_r2
# 无深度监督消融
bash tools/dist_train.sh configs/ep3/r3.py 4 --work-dir work_dirs/ep3_r3
# 时序 + dwsep head + flow 运动补偿
bash tools/dist_train.sh configs/ep3/r4_flow.py 4 --work-dir work_dirs/ep3_r4_flow

# 以下为 ep3/r1 EMA 微调实验（10 epoch，lr=1e-4）
bash tools/dist_train.sh configs/ep3/r5_iou_rare.py 4 --work-dir work_dirs/ep3_r5_iou_rare
bash tools/dist_train.sh configs/ep3/r6_depth_sweep.py 4 --work-dir work_dirs/ep3_r6_depth_sweep
bash tools/dist_train.sh configs/ep3/r7_temporal2.py 4 --work-dir work_dirs/ep3_r7_temporal2
bash tools/dist_train.sh configs/ep3/r8_fuse128.py 4 --work-dir work_dirs/ep3_r8_fuse128

# 验证（检测 mAP/NDS + occ mIoU；3 帧截断推理，速度慢于部署缓存推理）
python ep1_tools/validate_ckpt.py configs/ep3/r1.py \
    work_dirs/ep3_r1/epoch_20_ema.pth val/ep3_r1/
```

## 5. 已做的 smoke test

- MobileNetV4 预训练权重全量参数匹配加载（456 tensors，忽略 classifier），
  256×704 输出 `[2,160,16,44]` / `[2,960,8,22]`；`fuse_bn()` 前后输出
  max diff ~5e-5，折叠后无 BN 层；
- `BEVSharedTemporalFusion`：identity warp 误差 0；零初始化输出与当前
  shared 特征误差 0；mask=0 输出严格等于当前；反向梯度正常；
- 3 帧数据 pipeline：`idx=0` mask[0,0]，`idx=1` mask[1,0]，`idx=2` mask[1,1]，
  `prev2_img_inputs` 形状与 prev 一致，occ GT `(128,128,16)`、`gt_depth
  [6,256,704]`，bda 含随机旋转/缩放/平移；
- r1/r2 初始化权重 strict load 通过；GPU 单样本 forward+backward（r1/r2）
  全部 loss 有限、所有可训练参数有有限梯度（含 shared_temporal_fusion
  out_conv 梯度）、峰值显存约 1.4~1.6GB（B=1）；
- `ep1_tools/validate_ckpt.py ... --max-frames 2` 端到端验证通过；
- r2 dwsep head 参数量 43,156（标准 head 306,900），heatmap bias=-2.19。

## 6. 注意事项

- 递归融合训练是 3 帧截断（state 在 t-2 处截断为单帧 shared），部署时缓存
  `fused64` 会累积更长历史，存在轻微训练/推理历史长度差异；若需要严格一致，
  可后续做顺序状态缓存/更长展开，或按固定间隔重置缓存；
- `r1/r2` 需要从新的 MobileNetV4/FPN/head 训练足够轮数（20 epochs 起步）；
  5 轮这种短微调不足以看到新 backbone/增广收益；
- 目标 mAP 37/mIoU 35 需要训练+调参验证，尤其稀有类；可据验证结果调整
  `class_weight`、aug 强度、depth weight、CBGS 等；
- 部署前需在导出脚本中接入时序 wrapper + `backbone.fuse_bn()`，并保证
  ONNX 计算量 <100ms 预算；当前 `export_onnx.py` 仅支持单帧模型。

## 7. 额外验证（r0_static / r4_flow / temporal warmup）

- `r0_static` 单帧 pipeline 输出 `img_inputs` 7 元组、occ GT `(128,128,16)`、
  `gt_depth [6,256,704]`；`ckpts/ep3_static_init.pth` strict load 通过；
- `r4_flow`：flow 最后一层零初始化，初始融合输出与当前特征误差 0；
  非零 flow 会改变对齐采样结果（需 out_conv 非零时观测输出差异）；
  `ckpts/ep3_init_dwsep_flow.pth` strict load 通过；
- 时序预热：`model.set_temporal_enabled(False)` 时 `extract_feat` 走单帧
  路径（不跑 prev/prev2），`True` 时恢复 3 帧递归；两种路径初始输出一致；
- 所有新配置均可被 `Config.fromfile` 正确解析。

## 8. 编译友好性检验（OMG 2.1.6 / LQ560ProV200）

已完成 `omg --check` 验证，新增模块全部 NPU Supported：

| 模型/模块 | OMG check 算子数 | Unsupported |
|---|---:|---:|
| MobileNetV4（`fuse_bn()` 后） | 131 | 0 |
| `BEVSharedTemporalFusion`（无 flow） | 109 | 0 |
| `BEVSharedTemporalFusion`（带 flow） | 214 | 0 |
| `SeparateHead(use_dw_sep=True)`（dwsep head） | 36 | 0 |
| 完整 `r0_static`（MobileNetV4+FPN+view transformer+BEV encoder+标准 CenterHead+occ head） | 230 | 0 |
| 完整 `r4_flow` 时序模型（含 flow+dwsep+融合，部署 wrapper 接口） | 460 | 0 |

修复与注意事项：

- 发现并修复了 `_bilinear_warp` 中 `(ui >= 0) & (ui < W) & ...` 导出成 OMG
  不支持的 `And` / `GreaterOrEqual` 的问题；现改为 `Less` 判断 + float 掩码
  相乘，图中不再出现这两个算子；identity warp 误差仍为 0、首帧 mask 输出
  严格等于当前特征。
- MobileNetV4 训练时保留 BN，**导出前必须调用 `model.img_backbone.fuse_bn()`**；
  `ep1_tools/export_onnx.py` 已自动检测并调用，折叠后 ONNX 无
  BatchNormalization。`r0_static` 已用该脚本完整导出并通过 OMG check。
- 时序模型训练图中的 `build_warp_matrix` 含 `torch.inverse` 等非部署算子
  （只用于训练端生成对齐矩阵）；部署 wrapper 应把 `warp_mat` 作为外部输入
  （CPU/预处理根据 ego pose + bda 计算），同时输入缓存的 `prev_state64`
  [1,128,64,64] 和 `has_prev` [1,1]，输出检测结果、`occ_logits` 以及新的
  `state64` [1,128,64,64] 供下一帧缓存。完整临时 wrapper 已通过编译检验，
  正式部署导出脚本后续再接入校准数据生成。


## 9. 训练前审查补充

- ep3 时序配置（r1/r2/r3/r4）开启了 `SequentialControlHook` 前 3 个 epoch 关闭
  时序分支预热，这期间 `shared_temporal_fusion.*` 参数不参与前向/反传；已在
  `configs/ep3/r1.py`（r2/r3/r4 继承）加入 `find_unused_parameters = True`，
  避免 DDP 因未使用参数报错/挂起。
- `r0_static` 为单帧配置，不需要该选项。
- 训练前已复核：merge 后 config 的 `cbgs` 外层仍为 `CBGSDataset`
  （内层 `NuScenesDatasetOccpancy` 带 `with_prev/with_prev2=True`）、优化器为
  AdamW lr=2e-4、warmup=200 iters、step=[16]、samples_per_gpu=16；
  batch=2 collate 输出形状正确（`img_inputs/prev_img_inputs/prev2_img_inputs`
  各 7 元组，带 batch 维；`gt_depth [B,6,256,704]`、occ GT `[B,128,128,16]`）。


## 10. 新增微调配置 r5~r8（基于 ep3/r1 EMA，10 轮微调）

基线参考（3090 val）：

| 模型 | 参数量(Det head) | mAP | NDS | occ mIoU | mAVE |
|---|---:|---:|---:|---:|---:|
| ep3/r0 单帧标准头 | 306.9k | 0.2925 | 0.3930 | 32.79 | 0.8136 |
| ep3/r1 时序标准头 | 306.9k | **0.3192** | **0.4491** | 34.29 | 0.4303 |
| ep3/r2 时序 dwsep 头 | 43.2k | 0.2962 | 0.4252 | 34.67 | 0.4630 |

r1 各类别平均 AP（4 个 distance threshold 平均）：car .533、barrier .527、
traffic_cone .523、pedestrian .351、bus .316、motorcycle .262、truck .229、
bicycle .202、trailer .177、construction_vehicle .072。mAP 主要被
construction_vehicle/trailer/bicycle/truck/motorcycle 五类拉低，所以 r5~r8
围绕稀有类定位/深度/融合/时序简化展开（现有 r0~r4 配置不改动）。

### 10.1 `r5_iou_rare.py`

- `CenterHead` 新增参数（默认关闭，不影响 r0~r4）：
  - `iou_loss_weight=0.5`, `iou_loss_type='giou'`：对正样本解码后的 3D box
    计算旋转 3D IoU / GIoU loss（训练专用，使用 `mmcv.ops.diff_iou_rotated_3d`，
    仅 CUDA 训练可用，不进入导出图）；
  - `reg_class_weight=[1.0,1.5,2.5,1.0,2.0,1.0,1.5,2.0,1.2,1.0]`：同时加权
    回归 L1 正样本和 GIoU loss；
  - `class_weight` 调整为 `[0.8,1.3,2.5,0.8,2.2,0.8,1.5,1.8,1.0,0.8]`；
- 后处理放宽：`bbox_coder.max_num=1000, score_threshold=0.05` 和
  `model.test_cfg.pts.score_threshold=0.05, pre_max_size=2000, post_max_size=1000,
  max_per_img=1000`（仅后处理，部署需同步放宽 CPU NMS/topK 预算）；
- 其余结构/数据/时序与 r1 完全一致。

### 10.2 `r6_depth_sweep.py`

- 训练 pipeline 增加 `LoadPointsFromMultiSweeps(sweeps_num=4, test_mode=True,
  remove_close=True)`：用关键帧 + 最近 4 个 LiDAR sweep 生成更稠密的
  `gt_depth`（实测单样本非零深度像素约 14.9k -> 47.9k）；
- `img_view_transformer.depth_pre_residual=True`：在 1×1 depth_net 前加零初始化
  3×3 depth 残差块（标准 Conv/ReLU/Add，可编译）；
- `depth_loss_weight=0.10`（原 0.05；depth loss 用稳定 softmax CE）；
- 如多 sweep 数据耗时明显，可把 `sweeps_num` 调小（2/0）。

### 10.3 `r7_temporal2.py`

- 去掉 prev2：数据集/pipeline `with_prev2=False`，每样本只读取 current+prev
  12 张图（原 18 张），少一次 prev2 no_grad 前向；
- 模型结构不变：缺少 prev2 时 `BEVSharedTemporalFusion` 自动用上一帧单帧
  shared 特征作为 `prev_fused`（不再递归 t-2）；推理缓存上一帧单帧 shared BEV；
- 用于验证“只用上一帧”与 3 帧递归的精度/速度差异。

### 10.4 `r8_fuse128.py`

- 继承 r7（2 帧、不再有 prev2）；`shared_temporal_fusion` 使用
  `state_stride=1, use_hidden_dw=True`：
  - 取消 128→64 下采样，直接在共享 BEV 128×128 上做 Gather warp 和门控残差融合；
  - 融合分支：1×1 Conv(256→64) + 零初始化 depthwise 3×3 hidden 残差 + ReLU
    + 1×1 Conv(64→128) × sigmoid gate，残差加回当前 shared128（初始等价）；
  - 缓存状态为 128×128×128（fp32 8MB，原 64×64×128 为 2MB）；
  - warp/融合计算约增加 4 倍，需重点测试板端 <100ms 延迟；导出/部署 wrapper 需
    缓存上一帧 shared128 而非 fused64。
- 初始化由 ep3/r1 EMA 复制融合 1×1 卷积/backbone/head 等，新增 hidden_dw 零初始化。

### 10.5 新配置共同训练设置

- `load_from = ckpts/ep3_r{5,6,7,8}_init.pth`（从 ep3/r1 epoch_20_ema 生成）；
- `optimizer=AdamW, lr=1e-4`；`runner.max_epochs=10`；`lr_config.step=[8]`；
- `custom_hooks` 只保留 `MEGVIIEMAHook(init_updates=3862, max_keep_ckpts=2)`，
  不再使用 `SequentialControlHook`（时序从第 1 个 epoch 就开启，避免微调时
  白加载 prev 或丢弃已学到的时序权重）；
- `find_unused_parameters=False`（所有参数都参与前向）；
- r5/r6 仍为 3 帧时序（18 张图），r7/r8 为 2 帧（12 张图）。

### 10.6 已做的 smoke test

- 四个新配置的 warm-start ckpt strict load `missing=0 unexpected=0`；
- r6 单样本 `gt_depth`：`(6,256,704)`，非零像素 14859 -> 47978；
- r7/r8 训练/验证 pipeline 只剩 `img_inputs` + `prev_img_inputs`，无
  `prev2_img_inputs`，`Collect3D` 可选 key 正常；
- r5 CPU（用可微 fake IoU op 替身）`forward_train` 正常产生
  `task0.loss_iou`≈0.5 且可反向（真实训练使用 CUDA `diff_iou_rotated_3d`，
  已单独验证该 op 前向/反向正常）；
- r8 128×128 融合 CPU `forward_train` loss 全部有限，2 帧路径无 shape 错误。
