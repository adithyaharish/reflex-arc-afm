#!/bin/bash
#SBATCH --job-name=afm-seeds
#SBATCH --partition=a100_normal_q
#SBATCH --account=patdmlab
#SBATCH --array=0-29%10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15/logs/seed-%A_%a.out
#SBATCH --error=/home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15/logs/seed-%A_%a.err

set -euo pipefail
cd /home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15
PY=/home/ragul/ac_mode_3.1_code/.venv/bin/python
mkdir -p logs runs/seed10

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

TASK_IDX=$((SLURM_ARRAY_TASK_ID / 10))
SEED=$((SLURM_ARRAY_TASK_ID % 10))

case "$TASK_IDX" in
  0)
    TASK=3
    LIMIT=10
    GRID=eval_v4_seed10/grid_t3_L10.json
    OUT=runs/seed10/v4_t3_L10_s${SEED}
    ;;
  1)
    TASK=1
    LIMIT=10
    GRID=eval_v4_seed10/grid_t1_L10.json
    OUT=runs/seed10/v4_t1_L10_s${SEED}
    ;;
  2)
    TASK=2
    LIMIT=40
    GRID=eval_v4_seed10/grid_t2_L40.json
    OUT=runs/seed10/v4_t2_L40_s${SEED}
    ;;
  *)
    echo "Invalid task index: $TASK_IDX" >&2
    exit 2
    ;;
esac

echo "Running task $TASK seed $SEED on $HOSTNAME"
"$PY" train_ppo.py --task "$TASK" --worlds v4 --limit "$LIMIT" \
  --start-json "$GRID" --log-std-init -1 \
  --steps 150000 --envs 8 --seed "$SEED" --device cuda \
  --out "$OUT"
