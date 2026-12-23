# ep1 权重导出 ONNX（适配 LQ560 编译）

脚本：`ep1_tools/export_onnx.py`

## 用法

只需要 **配置路径、模型路径、输出 ONNX 路径**：

```bash
cd /home/fjm/tong/BEVDet
conda activate bevdet
python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx
```

默认参数：`configs/ep1/r1.py`、`ckpt/r1.pth`、`onnx/r1.onnx`、`--n-cap 184320`、
`--v-cap 13312`、`--num-calib-frames 4`、`--compile-data-root ../Compilation/data`。

## 输出

```text
onnx/r1.onnx                     # 仅 ONNX 模型文件（77,362,056 字节），onnx/ 下不再放其他数据

val/r1/export_r1.txt             # ORT vs PyTorch 校验记录 + 接口/算子/校准帧信息

../Compilation/data/             # 编译侧数据直接生成到这里（onnx 目录保持干净）
├── model/BEVDet/r1.onnx
└── BEVDet/
    ├── calibration/0000..0003/  # OMG 校准输入（img float32；索引 bins 按 ONNX 为 int32）
    │   └── img.bin / ranks_depth.bin / ranks_feat.bin / ends.bin / rank_starts.bin
    └── frames/1..4/             # 05_inference 运行时帧（ORTM 输入 FP32）
        ├── <token>_6x3x256x704.bin
        ├── ranks_depth.f32.bin / ranks_feat.f32.bin / ends.f32.bin / rank_starts.f32.bin
        ├── CAM_FRONT_LEFT.jpg ... CAM_BACK_RIGHT.jpg
        ├── meta.json
        └── occ_gt.bin / occ_mask_camera.bin
```

- `Compilation/app/BEVDet/00_init.sh` 会把 `data/model/BEVDet/r1.onnx` 拷到 `tmp_models/BEVDet.onnx`
  并生成 `input_cfg.yml`；`02_preprocess.sh` 会校验校准/帧数据并写出
  `data/BEVDet/calibration/dataset.txt`（相对路径）。
- 如果 `--compile-data-root` 指定的目录不存在（例如在非 3090 机器上运行），脚本会跳过
  编译侧数据生成并打印提示，只导出 ONNX 与 `val/r1/export_r1.txt`。

## ONNX 接口

### 输入（静态 shape，不固定外参）

| 名称 | 类型 | 形状 | 说明 |
|---|---|---|---|
| `img` | float32 | `[6, 3, 256, 704]` | 6 路相机 `PrepareImageInputs` 输入（同官方 `_6x3x256x704.bin`） |
| `ranks_depth` | int32 | `[184320]` | 按 BEV 体素排序的有效点索引（展平 `depth[6,59,16,44]` / volume 行号）；补位 `0`（补位行在有效点之后，`ends` 只索引有效范围） |
| `ranks_feat` | int32 | `[184320]` | 对应的 feat 行索引（展平 `feat[6,16,44,64]`，共 4224 行）；补位 `0`；直接 Gather feat/depth 后相乘，不再物化 249216×64 volume |
| `ends` | int32 | `[13312]` | 每个 BEV 体素在排序数组中的 cumsum 结束位置；补位最后一个有效 end |
| `rank_starts` | int32 | `[13312]` | 每个 BEV 体素编号 `y*128+x`；补位 `DUMMY=16384` |

新几何：`6×59×16×44 = 249,216` 点（旧 25.6m 版本为 `6×44×16×44 = 185,856`，已不兼容删除）。
nuScenes val 实测 `N_kept ≈ 179,300..179,971`（4 帧校准：179,328 / 179,804 / 179,811 / 179,513），
`N_vox` 最大约 11,977（4 帧校准：11,430 / 11,705 / 11,708 / 11,503），
因此收缩默认容量为 `N_CAP=184320`、`V_CAP=13312`（保留安全余量；dummy 仍为 16384）。
C++ 侧输入缓冲按 ONNX 输入 shape 动态分配，校准/帧 bin 与 `input_cfg.yml` 已按
`[184320] / [184320] / [13312] / [13312]` 重新生成。

主机侧索引生成（参考 `export_onnx.py::geometry_indices()`）：
`BEVDet.prepare_inputs → get_lidar_coor → voxel_pooling_prepare_v2`，得到
`ranks_depth[:n_kept]=rd`、`ends[:n_vox]=interval_starts+interval_lengths-1`、
`rank_starts[:n_vox]=ranks_bev[interval_starts]`，再按上述规则 padding。

### 输出

| 名称 | 类型 | 形状 | 说明 |
|---|---|---|---|
| `reg` | float32 | `[1, 2, 128, 128]` | (dx, dy) |
| `height` | float32 | `[1, 1, 128, 128]` | 中心高度 z |
| `dim` | float32 | `[1, 3, 128, 128]` | log(l, w, h) |
| `rot` | float32 | `[1, 2, 128, 128]` | (sin, cos) |
| `vel` | float32 | `[1, 2, 128, 128]` | (vx, vy) |
| `heatmap` | float32 | `[1, 10, 128, 128]` | 10 类中心点 logits |
| `occ` | int32 | `[1, 16, 128, 128]` | 占用类别标签：图内对 18 类做 ArgMax 压缩（channel=`dz`，空间 `(Y=row, X=col)`），输出约 1MB |

## 适配编译的处理

共 193 个算子，OMG 2.1.6 `--target LQ560ProV200 --check` 全部 NPU Supported：

```text
Conv 88, Clip 33, Relu 23, Add 16, Slice 6, Resize 4, Reshape 4, Gather 3,
Unsqueeze 3, Transpose 2, Concat 2, Cast 2, Softmax 1, Mul 1, CumSum 1, Sub 1,
ScatterND 1, Softplus 1, ArgMax 1
```

> **性能优化（已应用）**：
> 1. 去掉 volume 末尾补位零行的 `Concat`（`[249216,64]+[1,64]` 在 NPU 上是极慢的
>    `concat.indefinite.layer`，占原 162 ms 中 ~91 ms）：补位直接填 0，数值不变，
>    **162.095 ms → 70.673 ms**（6.17 → 14.15 fps）。
> 2. 新增 `ranks_feat` 输入，直接对 depth/feat 做 Gather 后相乘，不再构造 `[6,64,59,16,44]`
>    （16M 元素）完整体积；`Gather` 12.2→6.0 ms，乘法 ~6.5→~3.2 ms。
> 3. 收缩容量 `N_CAP 200000→184320`、`V_CAP 16384→13312`，Sub/Concat/ScatterND 同步减小
>    （ScatterND 相关 10.8→9.1 ms）。
> 4. occ 分支在 `occ_head` 后加 `Reshape + ArgMax(dim=2) + Cast(int32)`，输出
>    `[1,16,128,128]` 类别标签（18.9MB→1MB，ArgMax 本身约 2.4 ms，省掉原 FP32 输出拷贝）。
> 综合单核估算 **162.095 ms → 60.401 ms**（**16.56 fps** / 55.6M cycles）。

**占用分支裁剪 + 上采样**（新 r1 几何）：共享 BEV 为 `128×128@0.8m (±51.2m)`，
`R1OnnxWrapper.forward` 的 occ 分支与 `BEVDetDetOcc._occ_feat` 完全一致：
中心裁剪 `64×64 (±25.6m@0.8m)`（2 个 Slice，对应起点由 0/32 变 32/96）→
`F.interpolate(..., size=(128,128), mode='bilinear', align_corners=False)` →
`occ_head.forward_nchw`；导出后多出的 1 个 Resize 与原有 3 个 Resize 一起固化为
常量 `sizes` + `coordinate_transformation_mode=pytorch_half_pixel`。
最终 `occ` 输出仍为 `[1,288,128,128]`，对应中心 `±25.6m@0.4m`，C++ 占用解码/可视化不变。

1. **动态几何索引输入**：view transformer 用标准算子
   `Gather -> Mul -> CumSum -> Gather -> Sub -> ScatterND` 完成 voxel pooling，不依赖 CUDA `bev_pool_v2`；
   几何索引由主机逐帧提供（`ranks_depth / ends / rank_starts`）。
2. **静态 shape 清理**：导出后折叠 Constant、把 4 个 `Resize`（FPN 3 个 + occ 分支 1 个）固定为常量 `sizes` 且设为
   `coordinate_transformation_mode=pytorch_half_pixel`（与官方优化 ONNX 一致）、删除 tracing 动态 Shape 链、
   删除 Identity、DCE，并用 `onnx.shape_inference` 断言全部张量 shape 静态。
3. **干净的 ScatterND 导出**：通过 `torch.library` 注册 `bevdet_ops::scatter_nd`，
   symbolic 直接发出 `Unsqueeze -> Cast(int64) -> ScatterND`；BEV 缓冲 channel-last `[16385,64]`，
   末行 16384 为补位 dummy，ScatterND 后 Slice/Reshape/Permute 回 `[1,64,128,128]`。
4. **规避 OMG 2.1.6 `VoxelPoolingToMatMulPass` 段错误**：导出用等价 shift-pad 差分：
   `ge_prev = Concat([zero_row, ge[:-1]])`，`sums = ge - ge_prev`，不匹配该 pass。
5. **int32 索引 / FP32 外部输入**：与 `app/sparse` 一致：ONNX 输入为 int32，校准 bin 按 int32 写，
   `input_cfg.yml` 声明 `data_type: FP32`，ORTM 输入统一为 FP32。
6. **量化**：默认 `MaxMin / S8 / weight per-channel`，4 帧校准（覆盖 val 两种相机标定）。
   正式上板可扩充校准帧，参考 `app/sparse` 对几何/索引路径加 `quant_tensors: FP16` 或 QAT。

## 校验结果（3090，ckpt/r1.pth 新配置，仅部分训练）

```text
Calibration frames: [1727, 2103, 3133, 5042]
frame=0 idx=1727 n_kept=179328 n_vox=11430 max_abs_diff=0.0139854 max_rel_diff=0.00639 occ_label_mismatch=9/262144
frame=1 idx=2103 n_kept=179804 n_vox=11705 max_abs_diff=0.0114425 max_rel_diff=0.00557 occ_label_mismatch=3/262144
frame=2 idx=3133 n_kept=179811 n_vox=11708 max_abs_diff=0.0147225 max_rel_diff=0.00301 occ_label_mismatch=8/262144
frame=3 idx=5042 n_kept=179513 n_vox=11503 max_abs_diff=0.00499344 max_rel_diff=0.00333 occ_label_mismatch=12/262144
wrapper_vs_model idx=1727 reg:0 height:0 dim:0 rot:0 vel:0 heatmap:0 occ_label_mismatch:0
```

（完整逐输出数值见 `val/r1/export_r1.txt`。`max_abs_diff` 为 7 个输出中最大绝对误差，
ORT 1.18 CPU vs PyTorch wrapper；新 ckpt 的 `vel` 输出幅值可达 ~11，绝对误差 ~0.03 对应
相对误差 ~0.3%；校验容差为 `atol=1e-2, rtol=1e-2`（`|err| <= 1e-2 + 1e-2*|ref|`），
`wrapper_vs_model` 逐输出完全一致（occ_argmax 标签差异 0），说明裁剪/上采样、ArgMax 压缩与导出图正确。）
