# RDED-CL benchmark results

All runs used the same NVIDIA RTX A6000 configuration and seed `0`.
The selection metric was the final Class-IL accuracy after all 10
`seq-imagenet-r` tasks.

## Last-three-commit comparison

| Rank | Commit | Final Class-IL | Final Task-IL | Slurm job |
| ---: | --- | ---: | ---: | ---: |
| 1 | `8f9e143` | **76.03%** | 90.85% | 7181080 |
| 2 | `bd2aa60` | 76.01% | 91.19% | 7181082 |
| 3 | `36b3e4b` | 75.41% | 90.72% | 7181081 |

The winning base commit was `8f9e1430500ab6233d22753b5dc4eefd80546951`.

## Finalized cleanup verification

The finalized `finalized/rded-cleanup` branch was rerun after the old `RDED/`
directory was deleted and the required runtime was moved to
`cl_utils/replay_synthesis.py`.

- Slurm job: `7181237`
- State: `COMPLETED`
- Exit code: `0:0`
- Final Class-IL: **76.03%**
- Final Task-IL: **90.85%**
- Runtime: 43 minutes 28 seconds

Every intermediate Class-IL checkpoint matched the winning base commit:

`95.58, 89.29, 88.74, 84.55, 82.91, 82.53, 79.77, 77.60, 76.66, 76.03`

## Command

```bash
python mammoth/main.py \
  --model er_rded \
  --dataset seq-imagenet-r \
  --backbone vit \
  --lr 0.005 \
  --batch_size 32 \
  --buffer_size 500 \
  --minibatch_size 32 \
  --n_epochs 5 \
  --rded_root . \
  --rded_bridge_rel scripts/rded_bridge.py \
  --rded_teacher_dataset imagenet-r \
  --rded_adaptive_quota 1 \
  --rded_protected_budget 500 \
  --rded_factor 2 \
  --rded_num_crop 1 \
  --rded_mipc 20 \
  --rded_input_size 224 \
  --rded_store_raw_replay 0 \
  --rded_store_raw_selected 0 \
  --rded_buffer_augment none \
  --rded_replay_ce_weight 1.0 \
  --rded_der_weight 0.0 \
  --rded_paper_loss_weight 1.0 \
  --rded_paper_loss_temp 10.0 \
  --rded_balance_steps 50 \
  --rded_balance_lr_scale 0.1 \
  --rded_future_constraint 0 \
  --rded_use_slow_learner 1 \
  --rded_backbone_lr 0.0001 \
  --rded_head_lr 0.005 \
  --seed 0
```

The `.out` files in this directory are the original Slurm standard-output
logs for the three comparison runs and the finalized post-review run.

## CIFAR-10 log-mean-exp boundary-mix experiment

The supplied `er_rded_cifar10_logmeanexp_boundary_mix.py` variant was adapted
to use the internal replay-synthesis module and run with the requested command.

- Branch: `experiment/cifar10-boundary-mix`
- Slurm job: `7181330`
- State: `COMPLETED`
- Exit code: `0:0`
- Runtime: 31 minutes 9 seconds
- Adapted model SHA-256: `03dc714e9b36fcff0d5b2b916fd240238bb4f4c7d03ed1e6a8ee2fcd13b69ee2`
- Final Class-IL: **76.11%**
- Final Task-IL: **95.28%**

Class-IL after each task:

`98.50, 87.95, 79.07, 77.56, 76.11`

The final result is 2.11 percentage points above the approximately 74% target.
The exact submitted command is recorded in
`scripts/run_cifar10_boundary_mix.sbatch`; the raw stdout log is
`benchmark_results/cifar10-boundary-7181330.out`.
