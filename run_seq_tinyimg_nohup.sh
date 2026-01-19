#!/usr/bin/env bash
set -e

python mammoth/main.py \
  --dataset seq-tinyimg \
  --model icarl \
  --backbone resnet18 \
  --buffer_size 1000 \
  --lr 0.03 \
  --batch_size 64 \
  --minibatch_size 64 \
  --n_epochs 50 \
  --optim_wd 1e-5 \
  --seed 0 2>&1 | tee icarl_tinyimg_b1000_seed0.log

python mammoth/main.py \
  --dataset seq-tinyimg \
  --model er_ace \
  --backbone resnet18 \
  --buffer_size 1000 \
  --lr 0.03 \
  --batch_size 64 \
  --minibatch_size 64 \
  --n_epochs 50 \
  --seed 0 2>&1 | tee er_ace_run2_tinyimg_b1000_seed0.log

python mammoth/main.py \
  --dataset seq-tinyimg \
  --model er_ace \
  --backbone resnet18 \
  --buffer_size 1000 \
  --lr 0.03 \
  --batch_size 64 \
  --minibatch_size 64 \
  --n_epochs 50 \
  --seed 0 2>&1 | tee er_ace_run3_tinyimg_b1000_seed0.log
