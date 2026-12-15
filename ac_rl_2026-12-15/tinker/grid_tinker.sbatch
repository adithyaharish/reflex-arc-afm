#!/bin/bash
# TinkerCliffs (VT ARC), queue a100_normal_q: writes the start-settings grid (evaluate.py grid) of the
# problems given, but only grid files that are missing. You do not run this yourself:
# submit_tinker.sh submits it only when a grid file is missing. The zip ships all three files; a git
# clone of the repo does not (its .gitignore leaves out eval_v4/), which is why the repo has a grid job.
# Checked 2026-12-15: grids written by this code are identical (every row) to the shipped files.
#SBATCH --job-name=afm31_grid
#SBATCH --partition=a100_normal_q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
if [ $# -eq 0 ]; then echo "usage: sbatch ... tinker/grid_tinker.sbatch PROBLEM [PROBLEM ...]"; exit 1; fi
AFM_ENV=${AFM_ENV:-$HOME/envs/afm31_tinker}
if [ ! -f evaluate.py ]; then echo "submit from the ac_rl_2026-12-15 folder"; exit 1; fi
PY=${AFM_PYTHON:-python}          # AFM_PYTHON=/path/to/python: use that (e.g. the repo's .venv) instead of the conda env
if [ -z "${DRY_RUN:-}" ] && [ -z "${SKIP_ENV:-}" ] && [ -z "${AFM_PYTHON:-}" ]; then   # SKIP_ENV=1: current python
  module reset >/dev/null 2>&1 || true
  module load Miniforge3
  source activate "$AFM_ENV"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p eval_v4 logs
echo "$(date) host $(hostname) grids for problems $*"
for P in "$@"; do
  case $P in
    1) ARGS="--task 1 --limit 10"; F=eval_v4/grid_t1_L10_v4_grains.json ;;
    2) ARGS="--task 2"; F=eval_v4/grid_t2_v4_grains.json ;;          # task 2's own 40 nN
    3) ARGS="--task 3 --limit 10"; F=eval_v4/grid_t3_L10_v4_grains.json ;;
    *) echo "problem must be 1, 2 or 3"; exit 1 ;;
  esac
  if [ -f "$F" ]; then echo "$F exists: kept"; continue; fi
  CMD="$PY evaluate.py grid $ARGS --worlds v4 --procs ${SLURM_CPUS_PER_TASK:-8} --out $F"
  echo "$CMD"
  if [ -z "${DRY_RUN:-}" ]; then $CMD; fi
done
echo "$(date) done"
