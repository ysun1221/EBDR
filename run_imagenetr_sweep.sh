#!/usr/bin/env bash
set -euo pipefail

LOGDIR="logs/imagenet_r_er_rded_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

# activate venv (only venv, as you requested)
if [[ -f "venv/bin/activate" ]]; then
  source "venv/bin/activate"
else
  echo "[ERROR] venv/bin/activate not found. Run from repo root (where ./venv exists)."
  exit 1
fi

echo "[INFO] python=$(which python)" | tee -a "$LOGDIR/_env.log"
python -V | tee -a "$LOGDIR/_env.log"

run_one () {
  local name="$1"; shift
  local logfile="$LOGDIR/${name}.log"
  echo "========================" | tee -a "$logfile"
  echo "[RUN] $name @ $(date)"    | tee -a "$logfile"
  echo "[CMD] $*"                 | tee -a "$logfile"
  echo "========================" | tee -a "$logfile"
  stdbuf -oL -eL "$@" 2>&1 | tee -a "$logfile"
  echo "[DONE] $name @ $(date)" | tee -a "$logfile"
}

run_one "1_perclass2_lr001" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.01 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 1 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0

run_one "2_perclass1_lr001" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.01 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 1 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 1 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0

run_one "3_perclass2_lr001_kb1" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.01 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 1 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0 \
  --kd_k_batches 1

run_one "4_perclass2_lr0005_kb1" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.005 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 1 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0 \
  --kd_k_batches 1

run_one "5_perclass2_lr0005" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.005 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 1 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0

run_one "6_perclass2_lr0005_e5_kb1" python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.005 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 5 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 224 \
  --rded_arch_name vit_base_patch16_224 \
  --kd_replay 1 \
  --rded_replay_steps 1 \
  --rded_replay_bs 64 \
  --rded_store_raw_replay 1 \
  --rded_teacher_dataset imagenet-r \
  --rded_teacher_arch vit_base_patch16_224 \
  --seed 0 \
  --kd_k_batches 1

echo "[ALL DONE] logs in: $LOGDIR"
