#!/bin/bash
# TinkerCliffs (VT ARC), queue a100_normal_q: after the 10 seeds of a problem, picks the best seed
# (pick_best_seed.py). You do not run this yourself: submit_tinker.sh submits it.
#SBATCH --job-name=afm31_pick
#SBATCH --partition=a100_normal_q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
PROBLEM=${1:?usage: sbatch ... tinker/pick_tinker.sbatch PROBLEM(1|2|3)}
AFM_ENV=${AFM_ENV:-$HOME/envs/afm31_tinker}
if [ ! -f pick_best_seed.py ]; then echo "submit from the ac_rl_2026-12-15 folder"; exit 1; fi
PY=${AFM_PYTHON:-python}          # AFM_PYTHON=/path/to/python: use that (e.g. the repo's .venv) instead of the conda env
if [ -z "${DRY_RUN:-}" ] && [ -z "${SKIP_ENV:-}" ] && [ -z "${AFM_PYTHON:-}" ]; then   # SKIP_ENV=1: current python
  module reset >/dev/null 2>&1 || true
  module load Miniforge3
  source activate "$AFM_ENV"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CMD="$PY pick_best_seed.py --problem $PROBLEM --procs ${SLURM_CPUS_PER_TASK:-16} ${PICK_ARGS:-}"
echo "$(date) host $(hostname)"; echo "$CMD"
if [ -n "${DRY_RUN:-}" ]; then exit 0; fi
$CMD
