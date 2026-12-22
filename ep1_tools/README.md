# ep1_tools 索引

`configs/ep1/r1.py` 对应模型（BEVDet 检测 + FlashOCC 占用，单帧联合模型）的训练后工具脚本。

| 脚本 | 说明文档 |
|---|---|
| `validate_ckpt.py` | [README_validate.md](README_validate.md) — 全量 val 检测 mAP/NDS + 占用 mIoU 验证 |
| `visualize_ckpt.py` | [README_visualize.md](README_visualize.md) — 导出单 HTML 离线回放可视化（6 相机 + BEV + 占用） |
| `export_onnx.py` | [README_export.md](README_export.md) — 导出适配 LQ560 OMG 编译的 ONNX（含校准/运行时输入与 ORT 校验） |
| `prepare_sample.py` | 配合 `export_onnx.py` 生成 `Compilation/app/BEVDet` 用的 4 帧 runtime 样例数据 |

结果文件：
- `results/validate_r1.json` — 全量验证指标汇总
- `results/visualize_r1.html` — scene-0095 + scene-0103 离线回放页（10.67 MiB / 11,184,085 字节）
- `onnx/r1/` — 导出的 ONNX、校准数据、运行时输入、校验记录
