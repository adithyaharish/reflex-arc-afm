#!/bin/bash
# TinkerCliffs (VT ARC), queue a100_normal_q: trains ONE seed of one problem. You do not run this
# yourself: submit_tinker.sh submits it as a job array (array index = seed).
#SBATCH --job-name=afm31_train
#SBATCH --partition=a100_normal_q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
# The work runs on the 8 CPU cores (8 simulator environments, numba). PPO's small policy network
# runs on the CPU by default (DEVICE=cpu, as for every earlier result); DEVICE=cuda puts it on the
# A100, as the repo's slurm_10_seeds.sbatch does. The simulator never uses the GPU.

set -euo pipefail
PROBLEM=${1:?usage: sbatch ... tinker/train_tinker.sbatch PROBLEM(1|2|3)}
SEED=${SLURM_ARRAY_TASK_ID:?run as a job array: --array=0-9}
STEPS=${STEPS:-150000}            # 150,000 lines per run (agreed 2026-12-15)
ENVS=${ENVS:-8}
DEVICE=${DEVICE:-cpu}             # cpu (default) or cuda (the repo scripts' choice)
AFM_ENV=${AFM_ENV:-$HOME/envs/afm31_tinker}

if [ ! -f train_ppo.py ]; then echo "submit from the ac_rl_2026-12-15 folder"; exit 1; fi
PY=${AFM_PYTHON:-python}          # AFM_PYTHON=/path/to/python: use that (e.g. the repo's .venv) instead of the conda env
if [ -z "${DRY_RUN:-}" ] && [ -z "${SKIP_ENV:-}" ] && [ -z "${AFM_PYTHON:-}" ]; then   # SKIP_ENV=1: current python
  module reset >/dev/null 2>&1 || true
  module load Miniforge3
  source activate "$AFM_ENV"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

case $PROBLEM in
  1) GRID=eval_v4/grid_t1_L10_v4_grains.json; ARGS="--task 1 --worlds v4 --limit 10"; OUT=runs/v4_t1_L10_s$SEED ;;
  2) GRID=eval_v4/grid_t2_v4_grains.json; ARGS="--task 2 --worlds v4 --plain-best"; OUT=runs/v4_t2_s$SEED ;;
  3) GRID=eval_v4/grid_t3_L10_v4_grains.json; ARGS="--task 3 --worlds v4 --limit 10"; OUT=runs/v4_t3_L10_s$SEED ;;
  *) echo "problem must be 1, 2 or 3"; exit 1 ;;
esac
if [ ! -f "$GRID" ]; then echo "missing $GRID: submit with submit_tinker.sh (it runs grid_tinker.sbatch first)"; exit 1; fi
mkdir -p runs logs
CMD="$PY train_ppo.py $ARGS --start-json $GRID --log-std-init -1 --steps $STEPS --envs $ENVS --seed $SEED --device $DEVICE --out $OUT"
echo "$(date) host $(hostname) problem $PROBLEM seed $SEED device $DEVICE"
echo "$CMD"
if [ -n "${DRY_RUN:-}" ]; then exit 0; fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi
$PY -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
$CMD
echo "$(date) done"
