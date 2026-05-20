#!/bin/bash

set -u

WORKDIR="/home/liyan/RDED_CL/RDED_CL"
LOGDIR="$WORKDIR/log_cifar100_numcrop_sweep"
mkdir -p "$LOGDIR"

run_one() {
    local name="$1"
    local cmd="$2"
    local log="$LOGDIR/${name}.log"
    local status="$LOGDIR/${name}.status"

    echo "==================================================" | tee -a "$status"
    echo "Starting: $name" | tee -a "$status"
    echo "Workdir: $WORKDIR" | tee -a "$status"
    echo "Start time: $(date)" | tee -a "$status"
    echo "Command: $cmd" | tee -a "$status"

    (
        cd "$WORKDIR" || exit 1
        bash -lc "$cmd"
    ) > "$log" 2>&1

    local rc=$?
    echo "Exit code: $rc" | tee -a "$status"
    echo "End time: $(date)" | tee -a "$status"
    echo | tee -a "$status"
}

CMD1='python mammoth/main.py --model er_rded --dataset seq-cifar100 --backbone resnet18 --lr 0.1 --batch_size 128 --buffer_size 500 --minibatch_size 128 --n_epochs 30 --rded_root . --rded_bridge_rel scripts/rded_bridge.py --rded_per_class 5 --rded_factor 1 --rded_num_crop 1 --rded_mipc 300 --rded_input_size 32 --rded_arch_name resnet18_modified --kd_replay 1 --rded_replay_steps 1 --rded_replay_bs 128 --rded_store_raw_replay 0 --rded_teacher_dataset cifar100 --rded_teacher_arch resnet18_modified --seed 0'

CMD2='python mammoth/main.py --model er_rded --dataset seq-cifar100 --backbone resnet18 --lr 0.1 --batch_size 128 --buffer_size 500 --minibatch_size 128 --n_epochs 30 --rded_root . --rded_bridge_rel scripts/rded_bridge.py --rded_per_class 5 --rded_factor 1 --rded_num_crop 3 --rded_mipc 300 --rded_input_size 32 --rded_arch_name resnet18_modified --kd_replay 1 --rded_replay_steps 1 --rded_replay_bs 128 --rded_store_raw_replay 0 --rded_teacher_dataset cifar100 --rded_teacher_arch resnet18_modified --seed 0'

CMD3='python mammoth/main.py --model er_rded --dataset seq-cifar100 --backbone resnet18 --lr 0.1 --batch_size 128 --buffer_size 500 --minibatch_size 128 --n_epochs 30 --rded_root . --rded_bridge_rel scripts/rded_bridge.py --rded_per_class 5 --rded_factor 1 --rded_num_crop 5 --rded_mipc 300 --rded_input_size 32 --rded_arch_name resnet18_modified --kd_replay 1 --rded_replay_steps 1 --rded_replay_bs 128 --rded_store_raw_replay 0 --rded_teacher_dataset cifar100 --rded_teacher_arch resnet18_modified --seed 0'

CMD4='python mammoth/main.py --model er_rded --dataset seq-cifar100 --backbone resnet18 --lr 0.1 --batch_size 128 --buffer_size 500 --minibatch_size 128 --n_epochs 30 --rded_root . --rded_bridge_rel scripts/rded_bridge.py --rded_per_class 5 --rded_factor 1 --rded_num_crop 7 --rded_mipc 300 --rded_input_size 32 --rded_arch_name resnet18_modified --kd_replay 1 --rded_replay_steps 1 --rded_replay_bs 128 --rded_store_raw_replay 0 --rded_teacher_dataset cifar100 --rded_teacher_arch resnet18_modified --seed 0'

run_one "numcrop1_run1" "$CMD1"
run_one "numcrop1_run2" "$CMD1"

run_one "numcrop3_run1" "$CMD2"
run_one "numcrop3_run2" "$CMD2"

run_one "numcrop5_run1" "$CMD3"
run_one "numcrop5_run2" "$CMD3"

run_one "numcrop7_run1" "$CMD4"
run_one "numcrop7_run2" "$CMD4"

echo "All runs finished. Logs are in $LOGDIR"
