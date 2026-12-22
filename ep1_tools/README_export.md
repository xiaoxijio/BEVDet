# ep1 权重导出 ONNX（适配 LQ560 编译）

脚本：`ep1_tools/export_onnx.py`  
输入：`configs/ep1/r1.py` + `ckpts/r1.pth`  
输出目录：`onnx/r1/`（默认）

## 导出产物

```text
onnx/r1/
├── r1.onnx                 # 77,362,056 字节，静态 shape，干净算子图
├── input_cfg.yml           # OMG 量化/编译配置模板（calib_path 指向 dataset.txt）
├── dataset.txt             # 4 帧校准输入清单（每行 4 个 .bin，顺序与 ONNX 输入一致）
├── validation.txt          # ONNXRuntime vs PyTorch 数值校验结果
├── export_meta.json        # 输入/输出、capacity、算子统计、校准帧信息
├── calibration/0000..0003/ # OMG 校准二进制（按 ONNX 输入 dtype：img/idx 均 4 字节）
│   ├── img.bin             #   float32 [6,3,256,704]
│   ├── ranks_depth.bin     #   int32   [N_CAP]
│   ├── ends.bin            #   int32   [V_CAP]
│   └── rank_starts.bin     #   int32   [V_CAP]
└── runtime/0000..0003/     # PC 仿真/板端运行时输入（ORTM 输入统一为 FP32）
    ├── img.f32.bin
    ├── ranks_depth.f32.bin
    ├── ends.f32.bin
    └── rank_starts.f32.bin
```

## ONNX 接口

### 输入（与官方优化 ONNX 一致的单 `img` 入口，几何索引由主机逐帧生成）

| 名称 | 类型 | 形状 | 说明 |
|---|---|---|---|
| `img` | float32 | `[6, 3, 256, 704]` | `PrepareImageInputs` 预处理后的 6 路图像（与官方 `_6x3x256x704.bin` 完全一致） |
| `ranks_depth` | int32 | `[N_CAP]` | 按 BEV 体素排序后的有效点索引（展平 `depth[6,44,16,44]` / volume 行号）；不足 N_CAP 补 `N_ALL=185856`（指向追加的零行） |
| `ends` | int32 | `[V_CAP]` | 每个 BEV 体素分组在排序数组里的 cumsum 结束位置；不足 V_CAP 补最后一个有效 end（使补位差分恒为 0） |
| `rank_starts` | int32 | `[V_CAP]` | 每个体素分组的 BEV 网格编号 `y*128+x`；补位填 `DUMMY=16384`（ScatterND 写入额外一行后被 Slice 丢弃） |

默认 `N_CAP=112000`，`V_CAP=8192`（`--n-cap/--v-cap` 可调）。
r1 在 nuScenes val（6019 帧，含两套标定）上实际 `N_kept ≈ 106882..107252`，
`N_vox ≈ 6534..6946`，均远小于容量；如果新标定超过容量，导出/主机生成索引时会明确报错，
重新 `--n-cap / --v-cap` 导出即可。

主机侧索引生成：对每帧按训练完全相同的流程（`BEVDet.prepare_inputs` →
`get_lidar_coor(sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda)` →
`voxel_pooling_prepare_v2(coor)`）得到 `(rb, rd, rf, interval_starts, interval_lengths)`：

```python
ends_v = interval_starts + interval_lengths - 1
ranks_depth[:n_kept] = rd                      # 已按 ranks_bev 排序
ends[:n_vox] = ends_v                          # 补位 = ends_v[-1]
rank_starts[:n_vox] = rb[interval_starts]      # y*128 + x（Z=1）
```

导出脚本中的 `geometry_indices()` 就是该参考实现；`ep1_tools/prepare_sample.py`
用它为编译样例生成 runtime 帧数据。编译样例（`Compilation/app/BEVDet`）的 C++ 主机
直接读取预生成的 `*.f32.bin`；板端部署时可按同样公式由相机内外参+当前 BDA 实时生成
（或离线生成）。

### 输出

| 名称 | 类型 | 形状 | 说明 |
|---|---|---|---|
| `reg` | float32 | `[1, 2, 128, 128]` | CenterHead 中心偏移 (dx, dy) |
| `height` | float32 | `[1, 1, 128, 128]` | 中心高度 z（decode 后减 0.5*h 得框底 z） |
| `dim` | float32 | `[1, 3, 128, 128]` | log(l, w, h)，decode 时 exp |
| `rot` | float32 | `[1, 2, 128, 128]` | (sin, cos)，yaw=atan2 |
| `vel` | float32 | `[1, 2, 128, 128]` | (vx, vy) |
| `heatmap` | float32 | `[1, 10, 128, 128]` | 10 类中心点 logits（sigmoid 后 topk） |
| `occ` | float32 | `[1, 288, 128, 128]` | 占用 logits，channel = `dz*18 + cls`，空间维度 `(row=Y, col=X)` |

## 为适配编译做的处理

算子集合与官方 `bevdet-efficientnetHz-cbgs-relu6.onnx` / `flashocc_opt.onnx` 同族，
OMG 2.1.6（`--target LQ560ProV200`）检查结果：**187 个算子全部 NPU Supported**：

```text
Conv 88, Clip 33, Relu 23, Add 16, Slice 4, Unsqueeze 4, Resize 3,
Concat 3, Transpose 2, Reshape 2, Gather 2, Softmax 1, Mul 1,
CumSum 1, Sub 1, Cast 1, ScatterND 1, Softplus 1
```

关键改动：

1. **固定单输入 image + 动态几何索引输入**：权重无 BN（全部 Conv+bias，训练时已按 ONNX
   权重初始化），view transformer 采用标准算子 `Gather -> Mul -> CumSum -> Gather ->
   Sub -> ScatterND`，不再依赖 CUDA `bev_pool_v2`，也不将外参/内参固化进图；
   几何索引作为 3 个 int32 输入由主机逐帧提供。
2. **静态 shape**：导出后做图清理（`cleanup_onnx`）：
   - 把 `Constant` 节点折叠为 initializer；
   - 将 3 个 `Resize` 统一改写为 `Resize(X, '', '', sizes_const)` 且
     `coordinate_transformation_mode = pytorch_half_pixel`（与官方优化 ONNX 一致），
     删除 PyTorch tracing 产生的动态 Shape/Slice/Concat 链；
   - 删除 Identity，做 DCE（死代码/未用 initializer 清理），
     再用 `onnx.shape_inference` 断言所有张量 shape 均为静态；
   - 验证残留算子只有标准 NPU 算子。
3. **ScatterND 干净导出**：通过 `torch.library` 注册 `bevdet_ops::scatter_nd` 自定义算子，
   其 ONNX symbolic 直接发出 `Unsqueeze -> Cast(int64) -> ScatterND`（避免 PyTorch 1.13
   默认 index_copy/index_put 导出成 `ScatterElements/Where/ConstantOfShape` 等 OMG 不支持的算子）。
   采用 channel-last `[16385, 64]` 的 BEV 缓冲：`ScatterND(zeros[16385,64],
   indices=Unsqueeze(rank_starts)[V_CAP,1], updates=sums[V_CAP,64])`，最后一行 16384 为补位
   dummy slot，ScatterND 后 Slice 到 16384 行再 reshape/permute 成 `[1,64,128,128]`。
4. **规避 OMG 2.1.6 的 VoxelPoolingToMatMulPass 崩溃**：官方 flashocc 的
   `(Slice×3 -> Sub -> Concat -> Transpose -> Reshape -> ScatterND)` 经典差分布局会被该 pass
   匹配后转换；我们的动态版布局在去掉 Transpose/Reshape 后触发了该 pass 的段错误。
   导出改用数学等价的 shift-pad 差分：
   ```
   ge_prev = Concat([zero_row, Slice(ge, 0:V_CAP-1)], axis=0)
   sums    = Sub(ge, ge_prev)     # sums[0]=ge[0], sums[i]=ge[i]-ge[i-1]
   ```
   不再匹配该有 bug 的 pass，OMG 编译正常完成（约 1 分 37 秒生成 ORTM）。
5. **int32 索引输入 / FP32 外部输入**：OMG 2.1.6 的 `input_cfg.yml` 不接受 `INT32` 输入
   声明，与 `app/sparse`（SparseDrive）的做法一致：ONNX 输入为 int32，校准文件按 int32
   写出，`input_cfg.yml` 里统一声明 `data_type: FP32`，ORTM 输入张量统一为 FP32
   （索引数值 <= 185856，在 FP32 中精确表示；运行时 bin 也写 FP32）。

## 用法

```bash
cd /root/BEVDet

# 默认：读 configs/ep1/r1.py + ckpts/r1.pth，自动挑选 4 个不同场景/两种标定的 val 帧
/root/miniconda3/envs/bevdet/bin/python ep1_tools/export_onnx.py \
    --config configs/ep1/r1.py \
    --checkpoint ckpts/r1.pth \
    --output-dir onnx/r1 \
    --name r1 \
    --n-cap 112000 --v-cap 8192 \
    --opset 16

# 指定校准/验证帧、跳过验证
/root/miniconda3/envs/bevdet/bin/python ep1_tools/export_onnx.py \
    --calib-indices 1727 2103 3133 5042 --skip-verify

# 生成编译样例用的 runtime 帧数据（4 帧）
/root/miniconda3/envs/bevdet/bin/python ep1_tools/prepare_sample.py \
    --onnx-dir onnx/r1 --out /tmp/BEVDet_sample
```

导出脚本会在每个校准帧上对比 ONNXRuntime(CPU) 与 PyTorch wrapper 的输出
（`validation.txt`），并额外对比一次原始动态几何模型 vs 静态导出 wrapper（应为 0 误差）。

## 校验结果（ckpts/r1.pth）

```text
Calibration frames: [1727, 2103, 3133, 5042]  (4 个不同场景/覆盖两种标定)
frame=0 idx=1727 n_kept=107031 n_vox=6653 max_abs_diff=0.00161
frame=1 idx=2103 n_kept=106882 n_vox=6868 max_abs_diff=0.000959
frame=2 idx=3133 n_kept=106882 n_vox=6871 max_abs_diff=0.00155
frame=3 idx=5042 n_kept=107252 n_vox=6722 max_abs_diff=0.00245
wrapper_vs_model idx=1727 reg:0 height:0 dim:0 rot:0 vel:0 heatmap:0 occ:0
validation_passed=True
```

（max_abs_diff 为 7 个输出里最大绝对误差，occ logits 幅值约 45，属于浮点累加/算子融合差异量级。）

## 部署到编译工程

ONNX 与校准/样例数据需要放到 3090 编译机（`/home/fjm/tong/Compilation`）：

- `Compilation/data/model/BEVDet/r1.onnx` ← `onnx/r1/r1.onnx`
- `Compilation/data/BEVDet/calibration/0000..0003/*.bin` ← `onnx/r1/calibration/*`
- `Compilation/data/BEVDet/frames/1..4/` ← `prepare_sample.py` 输出（6 路 jpg、`meta.json`、
  model 输入/索引输入 runtime bin、`occ_gt.bin`、`occ_mask_camera.bin`）

然后按 `Compilation/app/BEVDet/README.md` 依次执行 `00_init.sh` ~ `05_inference.sh`。

## 注意事项

- `dataset.txt` 中写的是导出时的绝对路径；移动 `onnx/r1` 后需要重新生成（或使用
  `app/BEVDet/02_preprocess.sh` 在编译机上重写为相对路径）。
- 校准集只有 4 帧（MaxMin S8），用来打通 INT8 编译链接与仿真；不代表全量量化精度。
  正式上板前建议扩充代表性校准帧，并参考 `app/sparse` 的经验对几何/索引路径设置
  `quant_tensors: FP16` 或做 QAT。
- 几何索引输入容量 `N_CAP/V_CAP` 必须覆盖目标数据的最大点数/体素数；
  超过时导出与主机索引生成都会报错提示。
