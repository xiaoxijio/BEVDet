# ep1 权重导出 ONNX（适配 LQ560 编译）

脚本：`ep1_tools/export_onnx.py`

## 用法

只需要 **配置路径、模型路径、输出 ONNX 路径**：

```bash
cd /home/fjm/tong/BEVDet
conda activate bevdet
python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx
```

默认参数：`configs/ep1/r1.py`、`ckpt/r1.pth`、`onnx/r1.onnx`、`--n-cap 112000`、
`--v-cap 8192`、`--num-calib-frames 4`、`--compile-data-root ../Compilation/data`。

## 输出

```text
onnx/r1.onnx                     # 仅 ONNX 模型文件（77,362,056 字节），onnx/ 下不再放其他数据

val/r1/export_r1.txt             # ORT vs PyTorch 校验记录 + 接口/算子/校准帧信息

../Compilation/data/             # 编译侧数据直接生成到这里（onnx 目录保持干净）
├── model/BEVDet/r1.onnx
└── BEVDet/
    ├── calibration/0000..0003/  # OMG 校准输入（img float32；索引 bins 按 ONNX 为 int32）
    │   └── img.bin / ranks_depth.bin / ends.bin / rank_starts.bin
    └── frames/1..4/             # 05_inference 运行时帧（ORTM 输入 FP32）
        ├── <token>_6x3x256x704.bin
        ├── ranks_depth.f32.bin / ends.f32.bin / rank_starts.f32.bin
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
| `ranks_depth` | int32 | `[112000]` | 按 BEV 体素排序的有效点索引（展平 `depth[6,44,16,44]` / volume 行号）；补位 `N_ALL=185856`（零行） |
| `ends` | int32 | `[8192]` | 每个 BEV 体素在排序数组中的 cumsum 结束位置；补位最后一个有效 end |
| `rank_starts` | int32 | `[8192]` | 每个 BEV 体素编号 `y*128+x`；补位 `DUMMY=16384` |

`N_CAP/V_CAP` 可通过 `--n-cap/--v-cap` 调整；nuScenes val 两套标定实测
`N_kept ≈ 106882..107252`，`N_vox ≈ 6534..6946`。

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
| `occ` | float32 | `[1, 288, 128, 128]` | 占用 logits，channel=`dz*18+cls`，空间 `(Y=row, X=col)` |

## 适配编译的处理

共 187 个算子，OMG 2.1.6 `--target LQ560ProV200 --check` 全部 NPU Supported：

```text
Conv 88, Clip 33, Relu 23, Add 16, Slice 4, Unsqueeze 4, Resize 3, Concat 3,
Transpose 2, Reshape 2, Gather 2, Softmax 1, Mul 1, CumSum 1, Sub 1, Cast 1,
ScatterND 1, Softplus 1
```

1. **动态几何索引输入**：view transformer 用标准算子
   `Gather -> Mul -> CumSum -> Gather -> Sub -> ScatterND` 完成 voxel pooling，不依赖 CUDA `bev_pool_v2`；
   几何索引由主机逐帧提供（`ranks_depth / ends / rank_starts`）。
2. **静态 shape 清理**：导出后折叠 Constant、把 3 个 `Resize` 固定为常量 `sizes` 且设为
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

## 校验结果（3090，ckpt/r1.pth）

```text
Calibration frames: [1727, 2103, 3133, 5042]
frame=0 idx=1727 n_kept=107031 n_vox=6653 max_abs_diff=0.00284
frame=1 idx=2103 n_kept=106882 n_vox=6868 max_abs_diff=0.00352
frame=2 idx=3133 n_kept=106882 n_vox=6871 max_abs_diff=0.00385
frame=3 idx=5042 n_kept=107252 n_vox=6722 max_abs_diff=0.00478
wrapper_vs_model idx=1727 reg:0 height:0 dim:0 rot:0 vel:0 heatmap:0 occ:0
```

（`max_abs_diff` 为 7 个输出中最大绝对误差，ORT 1.18 CPU vs PyTorch wrapper；occ logits 幅值约 45，
属于浮点累加/算子融合差异；校验容差 1e-2。）
