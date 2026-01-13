#!/usr/bin/env bash
set -Eeuo pipefail

# ====== CONFIG ======
WORKDIR="${WORKDIR:-$PWD}"                 # repo root where you run mammoth/main.py
LOGDIR="${LOGDIR:-$WORKDIR/logs}"          # logs folder
PY="${PY:-python}"                         # python executable

# Choose ONE shutdown command that works on your machine:
# - If you are root: "shutdown -h now" or "poweroff"
# - If you need sudo: "sudo shutdown -h now"
SHUTDOWN_CMD="${SHUTDOWN_CMD:-sudo shutdown -h now}"

# Optional: GPU/misc env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
mkdir -p "$LOGDIR"

ts() { date +"%Y%m%d_%H%M%S"; }

run_one () {
  local name="$1"; shift
  local log="$LOGDIR/${name}_$(ts).log"

  echo "==================================================" | tee -a "$log"
  echo "[RUN] $name" | tee -a "$log"
  echo "[CMD] $*" | tee -a "$log"
  echo "[LOG] $log" | tee -a "$log"
  echo "==================================================" | tee -a "$log"

  (cd "$WORKDIR" && "$@") 2>&1 | tee -a "$log"
  echo "[DONE] $name (exit=$?)" | tee -a "$log"
  echo "" | tee -a "$log"
}

main () {
  echo "[INFO] Workdir: $WORKDIR"
  echo "[INFO] Logdir : $LOGDIR"
  echo "[INFO] Shutdown cmd: $SHUTDOWN_CMD"
  echo ""

  # 1
  run_one "01_er_buf2000_bs128_ep10" \
    $PY mammoth/main.py --model er --dataset seq-tinyimg --buffer_size 2000 --minibatch_size 128 --lr 0.1 --batch_size 128 --n_epochs 10

  # 2
  run_one "02_er_buf1000_bs64_ep10" \
    $PY mammoth/main.py --model er --dataset seq-tinyimg --buffer_size 1000 --minibatch_size 128 --lr 0.1 --batch_size 64 --n_epochs 10

  # 3
  run_one "03_er_buf2000_bs128_ep15" \
    $PY mammoth/main.py --model er --dataset seq-tinyimg --buffer_size 2000 --minibatch_size 128 --lr 0.1 --batch_size 128 --n_epochs 15

  # 4
  run_one "04_errded_buf1000_bs64_ep10_pc5" \
    $PY mammoth/main.py \
      --model er_rded \
      --dataset seq-tinyimg \
      --backbone resnet18 \
      --lr 0.1 \
      --batch_size 64 \
      --buffer_size 1000 \
      --minibatch_size 64 \
      --n_epochs 10 \
      --rded_root . \
      --rded_bridge_rel scripts/rded_bridge.py \
      --rded_per_class 5 \
      --rded_factor 1 \
      --rded_num_crop 5 \
      --rded_mipc 300 \
      --rded_input_size 64 \
      --rded_arch_name resnet18_modified \
      --kd_replay 1 \
      --rded_replay_steps 1 \
      --rded_replay_bs 128 \
      --rded_store_raw_replay 0 \
      --rded_teacher_dataset tinyimagenet

  # 5
  run_one "05_errded_buf200_bs128_ep10_pc1" \
    $PY mammoth/main.py \
      --model er_rded \
      --dataset seq-tinyimg \
      --backbone resnet18 \
      --lr 0.1 \
      --batch_size 128 \
      --buffer_size 200 \
      --minibatch_size 128 \
      --n_epochs 10 \
      --rded_root . \
      --rded_bridge_rel scripts/rded_bridge.py \
      --rded_per_class 1 \
      --rded_factor 1 \
      --rded_num_crop 5 \
      --rded_mipc 300 \
      --rded_input_size 64 \
      --rded_arch_name resnet18_modified \
      --kd_replay 1 \
      --rded_replay_steps 1 \
      --rded_replay_bs 128 \
      --rded_store_raw_replay 0 \
      --rded_teacher_dataset tinyimagenet

  # 6
  run_one "06_er_buf200_bs128_ep10" \
    $PY mammoth/main.py --model er --dataset seq-tinyimg --buffer_size 200 --minibatch_size 128 --lr 0.1 --batch_size 128 --n_epochs 10

  echo "[ALL DONE] All runs finished successfully."
  echo "[SHUTDOWN] Executing: $SHUTDOWN_CMD"
  eval "$SHUTDOWN_CMD"
}

main "$@"
