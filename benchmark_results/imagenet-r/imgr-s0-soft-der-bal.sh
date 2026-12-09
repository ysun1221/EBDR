#!/usr/bin/env bash
set -euo pipefail

# Set PYTHON_BIN to the Python executable for your EBDR environment.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec "${PYTHON_BIN:-python3}" mammoth/main.py \
  --model er_ebdr \
  --dataset seq-imagenet-r \
  --backbone vit \
  --code_optimization 2 \
  --ebdr_amp 1 \
  --lr 0.0003 \
  --optim_mom 0.9 \
  --batch_size 32 \
  --buffer_size 500 \
  --minibatch_size 32 \
  --n_epochs 5 \
  --ebdr_root . \
  --ebdr_bridge_rel scripts/ebdr_bridge.py \
  --ebdr_teacher_dataset imagenet-r \
  --ebdr_per_class 5 \
  --ebdr_adaptive_quota 1 \
  --ebdr_protected_budget 500 \
  --ebdr_factor 2 \
  --ebdr_num_crop 5 \
  --ebdr_mipc 200 \
  --ebdr_input_size 224 \
  --ebdr_store_raw_replay 0 \
  --ebdr_store_raw_selected 0 \
  --ebdr_buffer_augment none \
  --ebdr_interaction_energy 1 \
  --ebdr_interaction_lambda 0.05 \
  --ebdr_interaction_pool_mult 2.0 \
  --ebdr_interaction_temp 2.0 \
  --ebdr_interaction_steps 5 \
  --ebdr_target_mode patch_avg \
  --ebdr_use_slow_learner 0 \
  --ebdr_replay_ce_weight 0.8 \
  --ebdr_der_weight 0.5 \
  --ebdr_paper_loss_weight 1.0 \
  --ebdr_paper_loss_temp 2.0 \
  --ebdr_paper_loss_past_only 1 \
  --ebdr_balance_steps 50 \
  --ebdr_balance_lr_scale 0.25 \
  --ebdr_future_constraint 1 \
  --ebdr_past_constraint 0 \
  --ebdr_current_seen_ce_weight 0.0 \
  --ebdr_replay_seen_ce_weight 0.5 \
  --ebdr_debug \
  --seed 0
