#!/usr/bin/env bash
# ep1 自动训练队列：
#   1) 等待 r1 训练进程全部结束；检查 r1 最终权重存在
#   2) 用 /root/BEVDet/ckpts 下的基础权重生成 r2~r7 的 warm-start 初始化权重
#   3) 在 bevdet 环境中依次训练 r2、r3、r4、r5、r6、r7
# 所有输出追加到 work_dirs/ep1_auto_queue.log
set -o pipefail

cd /root/BEVDet || exit 1
mkdir -p work_dirs ckpts
LOG=/root/BEVDet/work_dirs/ep1_auto_queue.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }

log "queue script started (pid $$)"

# 显式激活 bevdet 环境，确保后续 python 都是 /root/miniconda3/envs/bevdet/bin/python
set +u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate bevdet
set -u
PY=$(command -v python || true)
log "python=$PY"
if [ "$PY" != "/root/miniconda3/envs/bevdet/bin/python" ]; then
  log "ERROR: python is not bevdet env: $PY"
  exit 1
fi
if ! "$PY" -c "import torch, mmcv, mmdet3d; assert torch.cuda.is_available()" >>"$LOG" 2>&1; then
  log "ERROR: bevdet env import/CUDA check failed"
  exit 1
fi
log "bevdet env OK: $("$PY" -c 'import torch,mmcv; print("torch",torch.__version__,"mmcv",mmcv.__version__)' 2>/dev/null)"

# 1) 等待 r1 训练进程结束
log "waiting for r1 training to finish..."
last_hb=0
while true; do
  # 只匹配真正的 r1 训练进程，避免匹配到启动它的父 shell（其 cmdline 里也包含该命令字符串）
  r1_pids=$(
    pgrep -f "^bash tools/dist_train\.sh configs/ep1/r1\.py" 2>/dev/null
    pgrep -f "^python -m torch\.distributed\.launch.*configs/ep1/r1\.py" 2>/dev/null
    pgrep -f "^/root/miniconda3/envs/bevdet/bin/python -u tools/train\.py.*configs/ep1/r1\.py" 2>/dev/null
  )
  r1_pids=$(echo "$r1_pids" | tr ' \n' '\n\n' | sort -u | tr '\n' ' ')
  if [ -z "${r1_pids// /}" ]; then
    break
  fi
  now=$(date +%s)
  if [ $((now - last_hb)) -ge 1800 ]; then
    latest_log=$(ls -t work_dirs/ep1_r1/*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ]; then
      log "r1 still running (pids: $r1_pids); latest: $(tail -1 "$latest_log" 2>/dev/null | cut -c1-220)"
    else
      log "r1 still running (pids: $r1_pids)"
    fi
    last_hb=$now
  fi
  sleep 30
done
log "r1 training process exited"
sleep 15

# 2) 检查 r1 最终权重
R1_CKPT="work_dirs/ep1_r1/epoch_20.pth"
if [ ! -f "$R1_CKPT" ]; then
  if [ -e work_dirs/ep1_r1/latest.pth ]; then
    cand=$(readlink -f work_dirs/ep1_r1/latest.pth)
    if [ -f "$cand" ]; then R1_CKPT="$cand"; fi
  fi
fi
if [ ! -f "$R1_CKPT" ]; then
  log "ERROR: r1 final checkpoint not found (epoch_20.pth / latest.pth); r1 may have failed, abort queue"
  exit 2
fi
log "r1 final ckpt: $R1_CKPT ($(stat -c%s "$R1_CKPT") bytes)"

# 3) 生成 r2~r7 warm-start 初始化权重
for i in 2 3 4 5 6 7; do
  log "building ckpts/ep1_r1_to_r$i.pth from $R1_CKPT"
  "$PY" tools/build_ep1_variant_ckpt.py "configs/ep1/r$i.py" \
      --base-ckpt "$R1_CKPT" --out "ckpts/ep1_r1_to_r$i.pth" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || [ ! -s "ckpts/ep1_r1_to_r$i.pth" ]; then
    log "ERROR: build ckpt failed for r$i (rc=$rc); abort queue"
    exit 3
  fi
  log "built ckpts/ep1_r1_to_r$i.pth"
done

# 4) 依次训练 r2~r7
results=""
for i in 2 3 4 5 6 7; do
  log "========== start training r$i =========="
  bash tools/dist_train.sh "configs/ep1/r$i.py" 4 --work-dir "work_dirs/ep1_r$i" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    log "========== r$i finished OK (rc=0) =========="
  else
    log "========== r$i FAILED (rc=$rc) =========="
  fi
  results="$results r$i:$rc"
  sleep 20
done
log "ALL DONE:$results"
