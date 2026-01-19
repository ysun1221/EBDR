#!/usr/bin/env bash
set -u

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# If LOG_FILE is passed in from the launcher, use it; otherwise fallback.
LOG_FILE="${LOG_FILE:-$LOG_DIR/seq-cifar100_runs_$(date +'%Y%m%d_%H%M%S').log}"

export PYTHONUNBUFFERED=1

{
  echo "============================================================"
  echo "START: $(date)"
  echo "PWD: $(pwd)"
  echo "LOG: $LOG_FILE"
  echo "============================================================"
  echo

  run_one () {
    local name="$1"
    shift
    echo "------------------------------"
    echo "RUN: $name"
    echo "TIME: $(date)"
    echo "CMD: $*"
    echo "------------------------------"
    "$@"
    local rc=$?
    echo "------------------------------"
    echo "DONE: $name | rc=$rc | TIME: $(date)"
    echo "------------------------------"
    echo
    return $rc
  }

  run_one "er_ace (seq-cifar100, buf=500, 5ep, seed=0)" \
    python mammoth/main.py \
      --model er_ace \
      --dataset seq-cifar100 \
      --backbone resnet18 \
      --buffer_size 500 \
      --lr 0.03 \
      --optim_mom 0 \
      --optim_wd 0 \
      --batch_size 128 \
      --minibatch_size 128 \
      --n_epochs 5 \
      --seed 0

  run_one "derpp (seq-cifar100, buf=500, 5ep, seed=0)" \
    python mammoth/main.py \
      --model derpp \
      --dataset seq-cifar100 \
      --backbone resnet18 \
      --buffer_size 500 \
      --lr 0.03 \
      --optim_mom 0 \
      --optim_wd 0 \
      --alpha 0.1 \
      --beta 0.5 \
      --batch_size 128 \
      --minibatch_size 128 \
      --n_epochs 5 \
      --seed 0

  run_one "er_rded (seq-cifar100, buf=500, 5ep, seed=0)" \
    python mammoth/main.py \
      --model er_rded \
      --dataset seq-cifar100 \
      --backbone resnet18 \
      --lr 0.1 \
      --batch_size 128 \
      --buffer_size 500 \
      --minibatch_size 128 \
      --n_epochs 5 \
      --rded_root . \
      --rded_bridge_rel scripts/rded_bridge.py \
      --rded_per_class 5 \
      --rded_factor 1 \
      --rded_num_crop 5 \
      --rded_mipc 300 \
      --rded_input_size 32 \
      --rded_arch_name resnet18_modified \
      --kd_replay 1 \
      --rded_replay_steps 1 \
      --rded_replay_bs 128 \
      --rded_store_raw_replay 0 \
      --rded_teacher_dataset cifar100 \
      --rded_teacher_arch resnet18_modified

  echo "============================================================"
  echo "ALL DONE: $(date)"
  echo "============================================================"
} 2>&1 | tee -a "$LOG_FILE"
