# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r10_costvol：在 ep2/r9_coarse_to_fine 基础上增加局部 cost volume
残差运动补偿 + 遮挡门控（r8 → r9 → r10 递进）。

相对 ep2/r9_coarse_to_fine 只改 shared_temporal_fusion 配置：
  * 在 64x64 细层，把当前特征与上一帧隐状态各用 1x1 卷积投影到 32 通道；
    对上一帧投影特征在 ego-motion warp 后的 3x3 邻域像素偏移 (-1,0,1) 上
    做 Gather 双线性采样，逐通道乘后求均值得到 9 通道局部相关 cost volume；
  * 小卷积网络 (9 -> 32, 3x3 + ReLU) 预测：
      - 逐像素残差 flow（2 通道，tanh 限幅 ±2 像素，最后一层零初始化，
        初始 flow=0 严格退化为 ego-motion 对齐）；
      - 1 通道遮挡 gate（sigmoid，初始 bias=2，近似保留历史），抑制运动
        物体错位/重影（如动态车辆留在上一帧 BEV 中的鬼影）；
  * 用 ego + 残差 flow 对上一帧 128 通道隐状态做二次 Gather 双线性 warp，
    乘以遮挡 gate 后送入细层 ConvGRU；
  * 全部标准 Conv/Gather/Mul/Add/Mean/Sigmoid/Tanh 算子，可导出编译；
    代价是 64x64 上 9 个偏移的 Gather（ONNX 算子数/延迟上升），部署前
    需按板端预算评估，可减小 cost_channels 或把 cost volume 放到粗层。

灵感来源：
  - SOLOFusion（CVPR 2023）：short-term cost volume 时序融合；
  - MVSNet / NeuralRecon 类局部匹配代价体（相关性体）思想；
  - BEVNeXt（CVPR 2024）发现单纯 ego-motion warp 对动态物体会错位，
    用遮挡 gate + 残差 flow 做运动补偿（替代 BEVFormer 可变形注意力）。

训练命令：
    bash tools/dist_train.sh configs/ep2/r10_costvol.py 4 \
        --work-dir work_dirs/ep2_r10_costvol
"""
_base_ = ['./r9_coarse_to_fine.py']

model = dict(
    shared_temporal_fusion=dict(
        use_cost_volume=True,
        cost_channels=32,
        cost_hidden_channels=32,
        cost_max_flow=2.0))
