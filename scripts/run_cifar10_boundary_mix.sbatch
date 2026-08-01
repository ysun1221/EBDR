#!/bin/bash
#SBATCH --job-name=rded-c10-boundary
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

: "${WORKTREE:?WORKTREE must point to the experiment checkout}"
: "${RUN_TAG:?RUN_TAG must identify this run}"

PYTHON_BIN=/cmlscratch/otailor/rded_cl_env/bin/python
export HF_HOME=/cmlscratch/otailor/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME=/cmlscratch/otailor/torch_cache
export PYTHONUNBUFFERED=1

cd "$WORKTREE"

echo "RUN_TAG=$RUN_TAG"
echo "WORKTREE=$WORKTREE"
echo "COMMIT=$(git rev-parse HEAD)"
echo "MODEL_SHA256=$(sha256sum mammoth/models/er_rded.py | awk '{print $1}')"
echo "HOST=$(hostname)"
nvidia-smi
"$PYTHON_BIN" -c 'import torch; print("torch", torch.__version__); print("cuda", torch.cuda.is_available()); print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'

"$PYTHON_BIN" mammoth/main.py \
  --model er_rded \
  --dataset seq-cifar10 \
  --backbone resnet18 \
  --lr 0.05 \
  --batch_size 32 \
  --buffer_size 500 \
  --minibatch_size 32 \
  --n_epochs 20 \
  --optimizer sgd \
  --optim_mom 0.0 \
  --optim_wd 0.0 \
  --rded_root /root/RDED_CL \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_teacher_dataset cifar10 \
  --rded_per_class 50 \
  --rded_adaptive_quota 1 \
  --rded_protected_budget 500 \
  --rded_factor 1 \
  --rded_num_crop 1 \
  --rded_mipc 300 \
  --rded_input_size 32 \
  --rded_store_raw_replay 0 \
  --rded_store_raw_selected 1 \
  --rded_interaction_energy 0 \
  --rded_target_mode composite \
  --rded_buffer_augment none \
  --rded_current_seen_ce_weight 0.0 \
  --rded_replay_seen_ce_weight 0.0 \
  --rded_replay_ce_weight 0.0 \
  --rded_paper_loss_weight 0.5 \
  --rded_paper_loss_temp 2.0 \
  --rded_der_weight 0.5 \
  --rded_balance_steps 20 \
  --rded_future_constraint 0 \
  --rded_past_constraint 0 \
  --rded_c10_use_lode_derpp 1 \
  --rded_c10_lode_alpha 0.2 \
  --rded_c10_lode_beta 0.75 \
  --rded_c10_lode_rho 0.05 \
  --rded_c10_lode_c 1.0 \
  --rded_debug \
  --seed 0

echo "BENCHMARK_COMPLETE=$RUN_TAG"
