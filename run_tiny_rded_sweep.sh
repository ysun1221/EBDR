#!/bin/bash

cd /home/liyan/RDED_CL
source venv/bin/activate
cd RDED_CL

mkdir -p logs/tiny_sweep

echo "======================================"
echo "TinyImageNet RDED sweep started"
date
hostname
nvidia-smi
echo "======================================"

run_exp () {
    NAME="$1"
    shift

    LOG="logs/tiny_sweep/${NAME}.log"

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
  --dataset seq-tinyimg \
  --backbone resnet18 \
  --batch_size 128 \
  --buffer_size 500 \
  --minibatch_size 128 \
  --n_epochs 50 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_adaptive_quota 1 \
  --rded_protected_budget 500 \
  --rded_input_size 64 \
  --rded_teacher_dataset tinyimagenet \
  --rded_teacher_arch resnet18_modified \
  --rded_store_raw_replay 0 \
  --rded_store_raw_selected 0 \
  --rded_replay_ce_weight 0.8 \
  --rded_der_weight 0.3 \
  --rded_xder_gamma 0.85 \
  --rded_future_constraint 1 \
  --rded_constr_eta 0.1 \
  --rded_constr_margin 0.3 \
  --kd_replay 0 \
  --seed 0 \
  --rded_debug"

run_exp tiny_A_factor1_noaug \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 1 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_buffer_augment none \
  --rded_balance_steps 0

run_exp tiny_B_factor2_noaug \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_buffer_augment none \
  --rded_balance_steps 0

run_exp tiny_C_factor1_ricap \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 1 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_buffer_augment ricap \
  --rded_balance_steps 80 \
  --rded_balance_lr_scale 0.05 \
  --rded_ricap_beta 0.3

run_exp tiny_D_factor2_ricap \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 2 \
  --rded_num_crop 5 \
  --rded_mipc 300 \
  --rded_buffer_augment ricap \
  --rded_balance_steps 80 \
  --rded_balance_lr_scale 0.05 \
  --rded_ricap_beta 0.3

run_exp tiny_E_factor1_numcrop10 \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 1 \
  --rded_num_crop 10 \
  --rded_mipc 300 \
  --rded_buffer_augment none \
  --rded_balance_steps 0

run_exp tiny_F_factor1_mipc600 \
python $BASE_ARGS \
  --lr 0.03 \
  --rded_per_class 2 \
  --rded_factor 1 \
  --rded_num_crop 5 \
  --rded_mipc 600 \
  --rded_buffer_augment none \
  --rded_balance_steps 0

echo ""
echo "======================================"
echo "All TinyImageNet experiments finished"
date
echo "Summary:"
grep -H -E "Accuracy for 10 task|Raw accuracy values" logs/tiny_sweep/*.log | tail -n 30 || true
echo "======================================"

# Uncomment only if you want auto shutdown after all runs finish:
# sudo shutdown -h now
