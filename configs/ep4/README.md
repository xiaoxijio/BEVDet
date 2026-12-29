# ep4：EfficientNetB0HZ 骨干对照实验（仅替换 backbone/neck）

目的：验证 ep3 的 r0、r5~r8 提升是否真的依赖 MobileNetV4 backbone，以及
ep3 的强增广/损失/时序融合在 EfficientNetB0HZ 上是否同样有效。

相对对应 ep3 配置，**只改两处**：
- `img_backbone`：`MobileNetV4Medium` → `EfficientNetB0HZ`（`_delete_=True` 完整替换）
- `img_neck.in_channels`：`[160, 960]` → `[112, 1280]`

其余数据增广（BEV rot/scale/flip/translate + occ 重采样、PMD、GridMask）、
class_weight、depth_loss、共享 BEV 时序融合、训练计划均继承 ep3 对应配置。

## 配置列表

| ep4 配置 | 来源 ep3 配置 | 说明 | 初始化 |
| --- | --- | --- | --- |
| `r0_static.py` | `ep3/r0_static.py` | 单帧强基线（无时序），20 epoch | `work_dirs/ep1_r1/epoch_20_ema.pth`（严格同结构） |
| `r1.py` | `ep3/r1.py` | 单帧 + 共享 BEV 时序融合，20 epoch（新增，r3/r5~r8 的时序基线） | `work_dirs/ep1_r1/epoch_20_ema.pth`（缺失的 `shared_temporal_fusion.*` 保持零初始化 out_conv） |
| `r3.py` | `ep3/r3.py` | 深度监督对照：`depth_loss_weight=0.0`，其余同 r1 | `work_dirs/ep1_r1/epoch_20_ema.pth` |
| `r5_iou_rare.py` | `ep3/r5_iou_rare.py` | 旋转 3D GIoU loss + 稀有类加权 + 放宽后处理，10 epoch | `ckpts/ep4_r5_init.pth` |
| `r6_depth_sweep.py` | `ep3/r6_depth_sweep.py` | 多 sweep 稠密深度 GT + `depth_pre_residual` + depth_loss 0.10，10 epoch | `ckpts/ep4_r6_init.pth` |
| `r7_temporal2.py` | `ep3/r7_temporal2.py` | 2 帧时序（current+prev，无 prev2），10 epoch | `ckpts/ep4_r7_init.pth` |
| `r8_fuse128.py` | `ep3/r8_fuse128.py` | 2 帧 + 128x128 直接融合（state_stride=1），10 epoch；融合计算量约 4x | `ckpts/ep4_r8_init.pth` |

参数规模：`ep4/r0_static` 18.277M（与 ep1/r1 相同）；`ep4/r1/r3/r5/r7` 18.352M
（+0.075M 时序融合）；`ep4/r6` 18.942M（+depth_pre 残差）；`ep4/r8` 18.335M。

## 关于 r5~r8 的 warm-start 来源（重要）

ep3/r5~r8 的配置继承 ep3/r1（含 `shared_temporal_fusion` 时序分支），ep3 README
中它们是从 **ep3/r1 的 EMA 权重** warm-start 微调的，不是从 ep3/r0_static
（单帧、无时序模块）来的。ep4/r0_static 同样没有 `shared_temporal_fusion` 参数。

因此：
- **推荐**：先训练 `ep4/r1`，再用 `ep4/r1` 的 EMA 生成 r5~r8 init（与 ep3 流程严格对齐）：
  ```bash
  # 推荐命令（ep4/r1 训练完成后）
  python tools/build_ep3_warmstart_ckpt.py configs/ep4/r5_iou_rare.py \
      --base-ckpt work_dirs/ep4_r1/epoch_20_ema.pth --out ckpts/ep4_r5_init.pth
  python tools/build_ep3_warmstart_ckpt.py configs/ep4/r6_depth_sweep.py \
      --base-ckpt work_dirs/ep4_r1/epoch_20_ema.pth --out ckpts/ep4_r6_init.pth
  python tools/build_ep3_warmstart_ckpt.py configs/ep4/r7_temporal2.py \
      --base-ckpt work_dirs/ep4_r1/epoch_20_ema.pth --out ckpts/ep4_r7_init.pth
  python tools/build_ep3_warmstart_ckpt.py configs/ep4/r8_fuse128.py \
      --base-ckpt work_dirs/ep4_r1/epoch_20_ema.pth --out ckpts/ep4_r8_init.pth
  ```
- 如果确实要从 ep4/r0_static 初始化：把上面的 `--base-ckpt` 换成
  `work_dirs/ep4_r0_static/epoch_20_ema.pth` 也能生成 checkpoint（会复制
  backbone/view transformer/BEV encoder/检测头/occ 头等公共权重），但
  `shared_temporal_fusion.*` 在 r0 中不存在，会保留模型构造时的默认初始化
  （仅 `out_conv` 为零，fuse_conv/gate_conv 等为随机初始化）。这样 r5~r8 的
  时序融合相当于从随机状态训练 10 轮，r7/r8 与 ep3/r7/r8 不可直接对比。

## 训练命令

```bash
cd /home/fjm/tong/BEVDet
# 基线：r0 单帧 / r1 时序 / r3 深度监督对照（均从 work_dirs/ep1_r1/epoch_20_ema.pth 初始化）
bash tools/dist_train.sh configs/ep4/r0_static.py 4 --work-dir work_dirs/ep4_r0_static
bash tools/dist_train.sh configs/ep4/r1.py 4 --work-dir work_dirs/ep4_r1
bash tools/dist_train.sh configs/ep4/r3.py 4 --work-dir work_dirs/ep4_r3
# 先按上面命令生成 ckpts/ep4_r5~r8_init.pth，再微调：
bash tools/dist_train.sh configs/ep4/r5_iou_rare.py 4 --work-dir work_dirs/ep4_r5_iou_rare
bash tools/dist_train.sh configs/ep4/r6_depth_sweep.py 4 --work-dir work_dirs/ep4_r6_depth_sweep
bash tools/dist_train.sh configs/ep4/r7_temporal2.py 4 --work-dir work_dirs/ep4_r7_temporal2
bash tools/dist_train.sh configs/ep4/r8_fuse128.py 4 --work-dir work_dirs/ep4_r8_fuse128
```

## 验证命令

```bash
python ep1_tools/validate_ckpt.py configs/ep4/r0_static.py \
    work_dirs/ep4_r0_static/epoch_20_ema.pth val/ep4_r0/
python ep1_tools/validate_ckpt.py configs/ep4/r1.py \
    work_dirs/ep4_r1/epoch_20_ema.pth val/ep4_r1/
python ep1_tools/validate_ckpt.py configs/ep4/r3.py \
    work_dirs/ep4_r3/epoch_20_ema.pth val/ep4_r3/
# r5~r8 同理，把配置、权重、输出目录对应替换即可
```

## 实验解读建议

- `ep4/r0_static` vs `ep3/r0_static`：在相同强增广/class_weight/depth_loss 下，
  只比较 EfficientNetB0HZ 与 MobileNetV4Medium 的 backbone 贡献。
- `ep4/r1` vs `ep3/r1`：在相同时序融合+强增广下比较 backbone；`ep4/r0_static`
  vs `ep4/r1` 可单独看时序融合在 EfficientNetB0 上的增益。
- `ep4/r3` vs `ep4/r1`：单独判断 `depth_loss_weight=0.05` 的贡献（对应 ep3/r3）。
- `ep4/r5~r8` vs `ep3/r5~r8`：骨架替换后的微调实验对照。
- ep3/r2 的 dwsep 检测头未加入 ep4：板上实测 ep3/r1（标准头）与 ep3/r2
  （dwsep 头）纯 NPU 时间几乎相同（96.50 vs 96.48 ms），但 r2 精度更低，
  因此本目录以 r0/r1/r3/r5~r8 为主；如仍需验证 dwsep 头在 EfficientNetB0
  下的效果，可再复制 ep3/r2 并替换 backbone。
