# ONNX 导出（`ep1_tools/export_onnx.py`）

环境：`conda activate bevdet`（3090 主机 `/home/fjm/miniconda3/envs/bevdet`）。

```bash
cd /home/fjm/tong/BEVDet
python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx
```

默认参数：`--chunk-size 16`、`--chunk-cap 16496`、`--num-calib-frames 4`、
`--compile-data-root ../Compilation/data`。所有参数默认即可，通常只需要写
配置路径、权重路径、输出 ONNX 路径。

输出：

```text
onnx/r1.onnx                         # 仅 ONNX 模型
val/r1/export_r1.txt                 # ORT vs PyTorch 数值校验记录
../Compilation/data/
  model/BEVDet/r1.onnx
  BEVDet/calibration/0000..0003/     # OMG 校准输入（img 为归一化 f32，几何为原始 int32）
    img.bin / ranks_depth.bin / ranks_feat.bin / chunk_voxel.bin
  BEVDet/frames/1..4/                # 运行时样例（全部数值按 ORTM 输入 f32 写入）
    <token>_6x3x256x704.bin / ranks_depth.f32.bin / ranks_feat.f32.bin /
    chunk_voxel.f32.bin / CAM_*.jpg / meta.json / occ_gt.bin / occ_mask_camera.bin
```

## 1. 模型接口（v2：分块体素池化 + 量化 occ_logits 输出）

| 输入 | ONNX dtype | shape | 说明 |
|---|---|---|---|
| `img` | float32 | `[6,3,256,704]` | 六路相机（FL,F,FR,BL,B,BR），归一化后 NCHW |
| `ranks_depth` | int32 | `[263936]` | 分块点索引：指向展平 depth `[6,59,16,44]`（249216），补位索引 `249216`（图内追加的零 depth 行） |
| `ranks_feat` | int32 | `[263936]` | 分块点 feat 行索引：指向 `[6,16,44,64]`（4224 行，图内追加 1 行零），补位索引 `4224` |
| `chunk_voxel` | int32 | `[16496]` | 每个分块所属 BEV 体素编号 `y*128+x`，补位 `16384`（ScatterND dummy 行） |

`N_PAD = CHUNK_CAP * CHUNK_SIZE = 16496 * 16 = 263936`；全量 val（6019 帧）G=16 时
最大 chunk 数为 16496（均值约 15886，n_kept 最大 180008，n_vox 最大 12100）。

| 输出 | ONNX dtype | shape | ORTM 运行时 dtype | 说明 |
|---|---|---|---|---|
| `reg` | float32 | `[1,2,128,128]` | F32 | 中心偏移 |
| `height` | float32 | `[1,1,128,128]` | F32 | 中心高度 |
| `dim` | float32 | `[1,3,128,128]` | F32 | log(l,w,h) |
| `rot` | float32 | `[1,2,128,128]` | F32 | (sin,cos) |
| `vel` | float32 | `[1,2,128,128]` | F32 | (vx,vy) |
| `heatmap` | float32 | `[1,10,128,128]` | F32 | 10 类中心点 logits |
| `occ_logits` | float32 | `[1,16,18,128,128]` | **UINT8（Quantized）** | 占用 18 类 logits；OMG `outputs` 配置为 `output_type: Quantized, data_type: u8`，板端 CPU 做 argmax（4.7MB 输出，比图内 ArgMax 快约 20ms 且避免量化 CumSum 累加误差） |

## 2. 为什么改成分块体素池化（v2 的核心优化）

v1 的 LSS view transformer 采用 `Gather -> Mul -> CumSum(axis=0, [184320,64]) -> Gather(end) -> Sub -> ScatterND`：
- 板端实测 `CumSum` 单独耗时约 **54 ms**（占总推理 147ms 的 37%）；PC 仿真器几乎把它算成 0，导致之前 PC 仿真 60ms vs 板端 147ms 的巨大差异。
- 更严重的是量化尺度：MaxMin 下 `Mul` 输出 scale≈0.1375，而全长 `CumSum` 输出 scale≈**87.9**，再靠 `end` 差分还原体素和，几乎把 LSS 特征量化破坏，INT8 精度从 occ mIoU 28 掉到 9。

v2 改为**分块体素池化**：
1. 主机按 BEV 体素分组的点序列，以 `CHUNK_SIZE=16` 切成定长分块，不足补零行索引；
2. 图内 `Gather(depth_pad) / Gather(feat_pad) -> Mul -> Reshape[C,16,64] -> ReduceSum(axis=1) -> ScatterND(reduction="add")` 直接累加到体素；
3. 不再有全长 CumSum，量化尺度恢复合理（`Mul` scale≈0.1375、`ReduceSum/ScatterND` scale≈0.291），板端实测纯 NPU 执行从 **147 ms 降到 75.7 ms**，且精度明显恢复。

ONNX 算子（v2，共 190 个，OMG check 全部 NPU Supported）：
`Conv 88, Clip 33, Relu 23, Add 16, Slice 5, Reshape 5, Resize 4, Concat 3,
Unsqueeze 3, Transpose 2, Gather 2, Softmax 1, Mul 1, ReduceSum 1, Cast 1,
ScatterND 1, Softplus 1`。

其它保留的导出处理：
- 4 个 `Resize`（FPN 3 个 + occ 分支 1 个）固化为常量 `sizes`，插值设为
  `pytorch_half_pixel`；occ 分支保持 `_occ_feat` 的 crop 64×64 + bilinear 上采样 128×128。
- 检测几何：`±51.2m / 0.8m` BEV，`out_size_factor=8`，`post_center_range=±61.2m`。
- 静态 shape 清理（折叠 Constant、删除 tracing Identity、验证无动态维度）。

## 3. 几何索引计算（`geometry_indices`）

与 `configs/ep1/r1.py` 的 `BEVDet.prepare_inputs + LSSViewTransformer.get_lidar_coor +
voxel_pooling_prepare_v2` 一致：
- 得到按体素排序的有效点 `rd / rf`、体素区间 `ends_v / starts_v`；
- 按每个体素的点序列每 16 个切一块：`ranks_depth/ranks_feat` 的有效块内不足补
  `DEPTH_ZERO=249216` / `FEAT_ZERO=4224`，总块数补到 `CHUNK_CAP=16496`（补位块
  `chunk_voxel=16384`）；
- 板端推导关系：`ranks_feat = (v // (59*704))*704 + v % 704`（`v=249216` 自动得到 4224）。
- 全量 val 的 chunk bin 预计算见板端工程 `pack_chunk_bins.py`（2.32 GiB，6019 帧，平均
  414 KB/帧，BDBIN002 紧凑格式）。

## 4. 数值校验（默认 4 帧校准帧）

`val/r1/export_r1.txt`（v2 实测）：

```text
inputs: [('img',[6,3,256,704]), ('ranks_depth',[263936]), ('ranks_feat',[263936]), ('chunk_voxel',[16496])]
outputs: ['reg','height','dim','rot','vel','heatmap','occ_logits']
ops: 190
frame=0 idx=1727 n_kept=179328 n_vox=11430 n_chunks=15644 max_abs_diff=0.000118 max_rel_diff=4.97e-05 occ_label_mismatch=0/262144
frame=1 idx=2103 n_kept=179804 n_vox=11705 n_chunks=16066 max_abs_diff=9.00e-05 max_rel_diff=8.17e-05 occ_label_mismatch=0/262144
frame=2 idx=3133 n_kept=179811 n_vox=11708 n_chunks=16070 max_abs_diff=0.000139 max_rel_diff=1.05e-04 occ_label_mismatch=0/262144
frame=3 idx=5042 n_kept=179513 n_vox=11503 n_chunks=15747 max_abs_diff=7.34e-05 max_rel_diff=7.26e-05 occ_label_mismatch=0/262144
wrapper_vs_model idx=1727 reg:6.43e-05 height:0.000282 dim:0.00116 rot:0.000885 vel:0.00195 heatmap:0.000778 occ_label_mismatch:0
validation_passed=True
```

`occ_label_mismatch=0/262144` 表示分块池化导出与原动态几何模型在占用类别上逐体素完全一致。

## 5. 校准数据说明

- `Compilation/data/BEVDet/calibration/*/img.bin`：`PrepareImageInputs` 归一化后的 float32；
  几何 `ranks_depth/ranks_feat/chunk_voxel.bin`：**原始 int32 字节**（OMG Binary 校准按
  ONNX 输入 int32 读取）。
- 运行时帧 `Compilation/data/BEVDet/frames/*/*.f32.bin`：ORTM 运行时输入为 F32，按数值
  float32 写（板端 app 也按 float 数值填充）。
- 校准帧数量/算法可通过 `export_onnx.py --num-calib-frames N` 与
  `Compilation/app/BEVDet/make_config.py --act-algo percentile --act-percent 0.9999`
  等调整；当前板端实测结果见 `Compilation/app/BEVDet/README.md`。
