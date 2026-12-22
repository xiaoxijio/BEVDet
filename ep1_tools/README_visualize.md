# ep1 权重可视化（单 HTML 离线回放）

脚本：`ep1_tools/visualize_ckpt.py`  
输入：`configs/ep1/r1.py` + `ckpts/r1.pth`  
输出：一个自包含的 HTML 文件（默认 `ep1_tools/results/visualize_r1.html`）

## 功能

对选定 nuScenes `val` 场景逐帧运行 r1 模型（PyTorch 推理），把 6 路相机图、检测框、
BEV 检测、占用预测/真值等全部内嵌到单个 HTML 中，离线浏览器直接打开即可回放：

- **6 路相机视图**：左前 / 正前 / 右前 / 左后 / 正后 / 右后，叠加 3D 框投影
  - 预测框：按类别颜色实线；按“显示阈值”过滤
  - 真值框：白色虚线（由 `meta.json` 对应的 `ann_infos` 生成，相机真值可开关）
- **鸟瞰检测（±25.6 m）**：网格 10 m，自车三角，预测框（实线彩色，带朝向线）与真值框（白色虚线）
- **占用预测 / 占用真值（±25.6 m）**：128×128 的 top-down 图，颜色为 18 类占用类别；
  按“相机可见区域内最高的非空体素”渲染（使用 GT 的 `mask_camera`，类别 17=free 视为空）
- **控制条**：场景下拉、上一帧/播放/下一帧、帧号输入、全局进度条、场景内帧号、
  显示阈值滑条（默认 0.30）、占用真值开关、相机真值开关、播放帧率（1/2/4/8 帧/秒）
- **交互**：点击任意相机画面放大（lightbox，Esc/点击关闭）；键盘 ← → 切帧、空格播放/暂停
- 顶部右侧显示每帧 PyTorch 推理时间（ms）、当前阈值下预测框数、GT 框数

参考样式：与 `VideoBEV 单核实板回放` 风格一致的深色回放界面（本实现为纯静态 HTML/CSS/JS，无外部依赖）。

## 用法

```bash
cd /root/BEVDet

# 默认（scene-0095 + scene-0103，共 79 帧，约 10.7 MiB）
/root/miniconda3/envs/bevdet/bin/python ep1_tools/visualize_ckpt.py \
    --config configs/ep1/r1.py \
    --checkpoint ckpts/r1.pth \
    --out ep1_tools/results/visualize_r1.html

# 只可视化某个场景 / 前 N 帧 / 调整阈值与图像尺寸
/root/miniconda3/envs/bevdet/bin/python ep1_tools/visualize_ckpt.py \
    --scenes scene-0095 scene-0103 \
    --max-frames-per-scene 0 \
    --threshold 0.30 \
    --image-width 416 --jpeg-quality 58 \
    --fps 2 \
    --out ep1_tools/results/visualize_r1.html
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `configs/ep1/r1.py` | 模型配置 |
| `--checkpoint` | `ckpts/r1.pth` | 权重 |
| `--scenes` | `scene-0095 scene-0103`（存在时） | 场景名列表（来自 `occ_path` 的父目录名，如 `scene-0095`） |
| `--out` | `ep1_tools/results/visualize_r1.html` | 输出 HTML |
| `--threshold` | `0.30` | 初始显示阈值（0~1） |
| `--image-width` | `416` | 内嵌相机图宽度（16:9，高 234） |
| `--jpeg-quality` | `58` | 内嵌 JPEG 质量（影响体积） |
| `--max-frames-per-scene` | `0` | 每个场景最多取多少帧（0=全部） |
| `--gpu-id` | `0` | 推理 GPU |
| `--fps` | `2` | 默认回放帧率 |

## 输出与查看

- 生成约 5.3 MB（单场景 39 帧）或 10.7 MB（两个场景 79 帧）的 HTML；
  可用 `scp` 拷回本地后用 Chrome/Edge/Firefox 直接打开，无需服务器。
- 每帧内嵌内容：
  - 6 张 416×234 JPEG（base64）；
  - 预测/GT 3D 框的 8 个角点（ego 坐标系，单位 m，z 为框底中心）；
  - 每路相机外参 `R`（sensor2ego 旋转，3×3）、`t`（sensor2ego 平移）、内参 `K`（1600×900 像素）；
  - 占用预测 / GT 的 128×128 top-down 类别图（原始 uint8 base64，页面用 18 色调色板渲染）。
- 页面所有坐标投影都在浏览器 Canvas 中完成：
  `p_cam = R^T (p_ego - t)`，`u = fx*x/z + cx`，`v = fy*y/z + cy`；
  预测框角点由 mmdet3d `LiDARInstance3DBoxes.corners` 计算；GT 框由 `ann_infos`
  的 z_center 转换为 z_bottom 后按同一约定计算。
- 示例结果：`ep1_tools/results/visualize_r1.html`（79 帧，10.67 MiB / 11,184,085 字节，生成约 71 s）。
- 冒烟/调样式可以用本机无头 Chrome 截图：

```bash
google-chrome --headless=new --no-sandbox --disable-gpu \
  --window-size=1600,900 --virtual-time-budget=6000 \
  --screenshot=viz.png file:///path/to/visualize_r1.html
```

## 注意事项

- 占用 top-down 图沿用 `mmdet3d/datasets/nuscenes_dataset_occ.py` 的“最高非空体素”思路，
  并按界面说明额外应用 GT `mask_camera`（相机可见区域），所以预测/真值两幅图使用同一可见区域掩码。
- 嵌入图像默认 416×234、JPEG q=58；想更清晰可提高 `--image-width/--jpeg-quality`，
  HTML 体积会相应增大。
- 脚本里的推理时间 `ms` 是单帧 `extract_feat + heads` 的 GPU 同步墙钟时间（warmup 后），
  仅用于界面显示，不代表板端时延。
- 该脚本只做可视化，不做 mAP/NDS/mIoU 汇总；精度验证请使用 `ep1_tools/validate_ckpt.py`。
