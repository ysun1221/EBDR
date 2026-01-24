#!/usr/bin/env bash
set -euo pipefail

cd ~/RDED_CL
source ./venv/bin/activate

mkdir -p logs/imagenetr_vit_kdweight_sweep

run_one () {
  local name="$1"; shift
  echo "===== START $name : $(date) =====" | tee -a "logs/imagenetr_vit_kdweight_sweep/${name}.log"
  "$@" 2>&1 | tee -a "logs/imagenetr_vit_kdweight_sweep/${name}.log"
  echo "===== END   $name : $(date) =====" | tee -a "logs/imagenetr_vit_kdweight_sweep/${name}.log"
}

run_one kdw0p10_pc2 \
  python mammoth/main.py \
    --model er_rded \
    --dataset seq-imagenet-r \
    --backbone vit \
    --lr 0.01 \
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
    --kd_loss_weight 0.1 \
    --kd_temperature 10 \
    --kd_region_kd 1 \
    --kd_region_sum 1 \
    --kd_k_batches 1 \
    --sl_lr_rps 0.005 \
    --sl_lr_cls 0.005

run_one kdw0p05_pc2 \
  python mammoth/main.py \
    --model er_rded \
    --dataset seq-imagenet-r \
    --backbone vit \
    --lr 0.01 \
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
    --kd_loss_weight 0.05 \
    --kd_temperature 10 \
    --kd_region_kd 1 \
    --kd_region_sum 1 \
    --kd_k_batches 1 \
    --sl_lr_rps 0.005 \
    --sl_lr_cls 0.005

run_one kdw0p05_pc1 \
  python mammoth/main.py \
    --model er_rded \
    --dataset seq-imagenet-r \
    --backbone vit \
    --lr 0.01 \
    --batch_size 128 \
    --buffer_size 500 \
    --minibatch_size 128 \
    --n_epochs 5 \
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
    --seed 0 \
    --kd_loss_weight 0.05 \
    --kd_temperature 10 \
    --kd_region_kd 1 \
    --kd_region_sum 1 \
    --kd_k_batches 1 \
    --sl_lr_rps 0.005 \
    --sl_lr_cls 0.005

run_one kdw0p20_pc1 \
  python mammoth/main.py \
    --model er_rded \
    --dataset seq-imagenet-r \
    --backbone vit \
    --lr 0.01 \
    --batch_size 128 \
    --buffer_size 500 \
    --minibatch_size 128 \
    --n_epochs 5 \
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
    --seed 0 \
    --kd_loss_weight 0.2 \
    --kd_temperature 10 \
    --kd_region_kd 1 \
    --kd_region_sum 1 \
    --kd_k_batches 1 \
    --sl_lr_rps 0.005 \
    --sl_lr_cls 0.005

echo "ALL DONE: $(date)" | tee -a logs/imagenetr_vit_kdweight_sweep/ALL_DONE.log
