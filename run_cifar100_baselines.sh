#!/usr/bin/env bash
set -euo pipefail

# === Activate venv (edit if your venv path is different) ===
source ./venv/bin/activate

mkdir -p logs

echo "[START] $(date) derpp" | tee -a logs/cifar100_baselines.log
python mammoth/main.py \
  --lr 0.03 \
  --minibatch_size 32 \
  --n_epochs 50 \
  --model derpp \
  --dataset seq-cifar100 \
  --buffer_size 500 \
  --alpha 0.3 \
  --beta 0.5 \
  2>&1 | tee -a logs/cifar100_baselines.log

echo "[DONE ] $(date) derpp" | tee -a logs/cifar100_baselines.log
echo "----------------------------------------" | tee -a logs/cifar100_baselines.log

echo "[START] $(date) er_ace" | tee -a logs/cifar100_baselines.log
python mammoth/main.py \
  --lr 0.03 \
  --optim_mom 0 \
  --optim_wd 0 \
  --minibatch_size 128 \
  --batch_size 128 \
  --n_epochs 50 \
  --model er_ace \
  --dataset seq-cifar100 \
  --buffer_size 500 \
  2>&1 | tee -a logs/cifar100_baselines.log

echo "[DONE ] $(date) er_ace" | tee -a logs/cifar100_baselines.log
echo "[ALL DONE] $(date)" | tee -a logs/cifar100_baselines.log
