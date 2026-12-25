# Copyright (c) Phongent Robotics. All rights reserved.
"""ep3/r4_flow：在 ep3/r2（MobileNetV4 + dwsep head）基础上加入可学习 BEV 运动补偿。

背景：
  ep3 的时序 warp 目前只做 ego-motion + bda 的刚体对齐，运动中的车辆/行人
  仍会错位。本配置在 64x64 融合状态上加入一个轻量 learnable flow：
    prev_ego = bilinear_warp(prev_state, ego_warp)
    flow = 4 * tanh(FlowNet(concat(cur64, prev_ego)))   # 单位：64x64 网格像素
    prev_aligned = bilinear_warp(prev_state, ego_warp, flow)
    delta = gate_fusion(cur64, prev_aligned)
  FlowNet 是 1x1 Conv(256->64)+ReLU+1x1 Conv(64->2)，最后一层零初始化，因此
  初始 flow=0，严格退化为仅 ego-motion 对齐；全部是标准 Conv/ReLU/Tanh/
  Gather/Mul/Add 算子，可导出编译；64x64 上额外计算很小。
  其余（MobileNetV4、强增广、深度监督 0.05、类别加权 heatmap、dwsep head、
  训练前 3 epoch 关闭时序预热、20 epoch）与 ep3/r2 一致。

初始化权重：ckpts/ep3_init_dwsep_flow.pth（由 tools/build_ep3_init_ckpt.py
生成，其余模块同 ep3_init_dwsep，flow_conv 为零初始化）。

训练命令：
    bash tools/dist_train.sh configs/ep3/r4_flow.py 4 --work-dir work_dirs/ep3_r4_flow
"""
_base_ = ['./r2.py']

model = dict(
    shared_temporal_fusion=dict(use_flow=True))

load_from = 'ckpts/ep3_init_dwsep_flow.pth'
