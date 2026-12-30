# Copyright (c) Phigent Robotics. All rights reserved.
"""ep2/r3_flow：在 ep2/r1 时序对齐上增加可学习 BEV flow 运动补偿。

相对 ep2/r1 只改融合模块：shared_temporal_fusion.use_flow=True。
先用 ego-motion+bda warp 对齐，再由轻量 FlowNet(256->64->2) 预测 64x64
网格位移（tanh 限幅 ±4 像素，最后一层零初始化），对所有上一帧融合 BEV 做
二次双线性 warp，用于补偿运动物体残留错位（类似 BEVFormer 的可变形采样思路，
但完全用 Conv/ReLU/Tanh/Gather/Mul/Add 标准算子）。
"""
_base_ = ['./r1.py']

model = dict(
    shared_temporal_fusion=dict(use_flow=True))
