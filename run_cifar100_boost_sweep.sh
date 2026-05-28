#!/bin/bash

cd /home/liyan/RDED_CL
source venv/bin/activate
cd RDED_CL

mkdir -p logs/cifar100_boost

echo "======================================"
echo "CIFAR100 RDED boost sweep started"
date
hostname
nvidia-smi
echo "======================================"

run_exp () {
    NAME="$1"
    shift

    LOG="logs/cifar100_boost/${NAME}.log"

    echo ""
    echo "======================================"
    echo "Starting experiment: ${NAME}"
    echo "Log file: ${LOG}"
    date
    echo "======================================"

    "$@" > "${LOG}" 2>&1

    echo ""
    echo "Finished experiment: ${NAME}"
    date
    echo "Final accuracy lines:"
    grep -E "Accuracy for 10 task|Raw accuracy values" "${LOG}" | tail -n 4 || true
    echo "======================================"
}

BASE_ARGS="mammoth/main.py \
  --model er_rded \
  --dataset seq-cifar100 \
  --backbone resnet18 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 50 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_per_class 5 \
  --rded_adaptive_quota 1 \
  --rded_protected_budget 500 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_input_size 32 \
  --rded_teacher_dataset cifar100 \
  --rded_teacher_arch resnet18_modified \
  --rded_store_raw_replay 0 \
  --rded_buffer_augment none \
  --rded_balance_steps 0 \
  --rded_der_weight 0.3 \
  --rded_replay_ce_weight 0.8 \
  --rded_xder_gamma 0.85 \
  --rded_future_constraint 1 \
  --rded_constr_eta 0.1 \
  --rded_constr_margin 0.3 \
  --kd_replay 0 \
  --seed 0 \
  --rded_debug"

# A. Stronger base training.
# Same cropped RDED buffer as your clean version, but lr=0.1 with milestones.
run_exp cifar_A_crop_lr01 \
python $BASE_ARGS \
  --lr 0.1 \
  --optim_mom 0.9 \
  --optim_wd 5e-4 \
  --lr_milestones 35 45 \
  --rded_factor 1 \
  --rded_store_raw_selected 0

# B. EBDR-style composite storage.
# Uses factor=2, so RDED stitches 4 selected patches into each stored replay image.
run_exp cifar_B_factor2_composite \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_factor 2 \
  --rded_store_raw_selected 0

# C. RDED-selected raw image storage.
# Uses RDED crop scoring to select samples, but stores the original raw images.
# This tests whether CIFAR-100 crop-only memory loses too much image context.
run_exp cifar_C_raw_selected \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_factor 1 \
  --rded_store_raw_selected 1

echo ""
echo "======================================"
echo "All CIFAR100 boost experiments finished"
date
echo "Summary:"
grep -H -E "Accuracy for 10 task|Raw accuracy values" logs/cifar100_boost/*.log | tail -n 20 || true
echo "======================================"

# Uncomment only if you want auto shutdown after all runs finish:
# sudo shutdown -h now
