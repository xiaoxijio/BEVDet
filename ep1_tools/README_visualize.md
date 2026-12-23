# ep1 权重可视化（单 HTML 离线回放）

脚本：`ep1_tools/visualize_ckpt.py`
输出：`val/r1/visualize_r1.html`（默认）

## 用法

只需要 **配置路径、模型路径、输出 HTML 路径**：

```bash
cd /home/fjm/tong/BEVDet
conda activate bevdet
python ep1_tools/visualize_ckpt.py configs/ep1/r1.py ckpt/r1.pth val/r1/visualize_r1.html
```

- 三个位置参数均有默认值：`configs/ep1/r1.py`、`ckpt/r1.pth`、`val/<checkpoint 名>/visualize_<checkpoint 名>.html`（r1 → `val/r1/visualize_r1.html`）
- 默认场景：`scene-0095` + `scene-0103`（共 79 帧）
- 可选参数（一般不需要）：`--scenes`、`--threshold 0.30`、`--image-width 416`、
  `--jpeg-quality 58`、`--max-frames-per-scene 0`、`--fps 2`、`--gpu-id 0`

## 页面内容

对选定 val 场景逐帧运行 r1 模型（PyTorch），把 6 路相机图、检测框、BEV 检测、
占用预测/真值全部内嵌到单个 HTML 中，离线浏览器直接打开即可回放：

- **6 路相机视图**：左前 / 正前 / 右前 / 左后 / 正后 / 右后，叠加 3D 框投影
  - 预测框：类别颜色实线，按“显示阈值”过滤
  - 真值框：白色虚线，可通过“相机真值”开关
- **鸟瞰检测（±51.2 m，新 r1 全范围 0.8m 网格）**：10 m 网格、自车三角、预测框（实色，带朝向线）、真值框（白色虚线）
- **占用预测 / 占用真值（±25.6 m）**：128×128 top-down 类别图（18 类配色），
  显示相机可见区域内最高的非空体素（使用 GT `mask_camera`，类 17=free 视为空）；
  占用分支与模型一致经过 `_occ_feat`（中心 64×64 裁剪 + 双线性上采样到 128×128）
- **控制条**：场景下拉、上一帧/播放/下一帧、帧号、全局进度条、场景内帧号、显示阈值滑条（默认 0.30）、
  占用真值开关、相机真值开关、播放帧率（1/2/4/8 帧/秒）
- **交互**：点击相机画面放大（lightbox，Esc/点击关闭）；键盘 ← → 切帧、空格播放/暂停
- 顶部右侧显示每帧推理时间（ms）、当前阈值下预测框数、GT 框数

## 示例输出

- 3090 上新 r1 配置实测生成约 21 秒，输出 `val/r1/visualize_r1.html`（79 帧，12.39 MiB / 12,994,196 字节）。
- 检测 BEV 显示范围从配置 `grid_config['x']` 自动读取（当前 ±51.2 m），页面标题同步显示 `±51.2 m`。
- 每帧内嵌：6 张 416×234 JPEG（base64）、预测/GT 框的 8 个角点（ego 系，m）、
  每路相机 `R`（sensor2ego）/`t`/`K`、占用预测/GT 的 128×128 类别图（uint8 base64）。
- 浏览器内用 Canvas 投影：`p_cam = R^T (p_ego - t)`，`u = fx*x/z + cx`，`v = fy*y/z + cy`。

## 无头截图检查（可选）

```bash
google-chrome --headless=new --no-sandbox --disable-gpu \
  --window-size=1600,900 --virtual-time-budget=6000 \
  --screenshot=viz.png file:///home/fjm/tong/BEVDet/val/r1/visualize_r1.html
```
