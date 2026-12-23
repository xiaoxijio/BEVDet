# ep1_tools 索引

`configs/ep1/r1.py` 对应模型（BEVDet 检测 + FlashOCC 占用，单帧联合模型）的训练后工具脚本。
环境：`conda activate bevdet`（当前 3090 主机 `/home/fjm/miniconda3/envs/bevdet` 已安装
本仓库 mmdet3d 及 onnx / onnxruntime）。

| 脚本 | 说明文档 |
|---|---|
| `validate_ckpt.py` | [README_validate.md](README_validate.md) — val 检测 mAP/NDS + 占用 mIoU 联合评估 |
| `visualize_ckpt.py` | [README_visualize.md](README_visualize.md) — 生成单 HTML 离线回放可视化 |
| `export_onnx.py` | [README_export.md](README_export.md) — 导出适配 LQ560 编译的 ONNX，并直接写入编译侧数据 |

常用命令（全部只需要：配置路径、模型路径、输出路径）：

```bash
cd /home/fjm/tong/BEVDet
conda activate bevdet

# 验证：检测 mAP/NDS 与占用 mIoU 一起评估，结果写入 val/r1/
python ep1_tools/validate_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/

# 可视化：单 HTML 离线回放（6 相机 + BEV + 占用）
python ep1_tools/visualize_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/visualize_r1.html

# 导出 ONNX（同时直接生成编译侧数据到 ../Compilation/data）
python ep1_tools/export_onnx.py configs/ep1/r1.py ckpt/r1.pth onnx/r1.onnx
```

输出约定：每个模型输出到自己的目录 `val/<模型名>/`（例如 r1 → `val/r1/`）。

- `val/r1/`：验证、可视化、导出校验的全部输出
  - `validate_r1.json` / `validate_r1.log`（开头即 RESULT：mAP / NDS / occ mIoU）
  - `bbox/pts_bbox/`（nuScenes 官方检测评估原始文件）
  - `visualize_r1.html`
  - `export_r1.txt`（ONNX 导出与 ORT 数值校验记录）
- `onnx/r1.onnx`：仅 ONNX 模型文件
- `../Compilation/data/`：编译侧数据（`model/BEVDet/r1.onnx`、`BEVDet/calibration/`、
  `BEVDet/frames/`），由 `export_onnx.py` 直接生成，不再放到 `onnx/` 下

不指定第三个参数时，验证/可视化默认输出到 `val/<checkpoint 文件名>/`（`ckpt/r1.pth` → `val/r1/`）。
