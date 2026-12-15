#!/bin/bash
# TinkerCliffs A100 (VT ARC): adds the organisers' BO method (Liu et al. 2025) to the problem 1-3
# comparison, AFTER your training has finished. No training. Run from the package folder
# (the one that holds ac_rl_2026-12-15 and bo_baseline_2026-12-15):
#   sbatch --account=YOUR_ALLOCATION bo_baseline_2026-12-15/bo_tinker.sbatch
#SBATCH --job-name=afm31_bo
#SBATCH --partition=a100_normal_q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=bo_baseline_2026-12-15/bo_%j.out

set -euo pipefail
AFM_ENV=${AFM_ENV:-$HOME/envs/afm31_tinker}
if [ ! -d ac_rl_2026-12-15 ] || [ ! -d bo_baseline_2026-12-15 ]; then
  echo "submit from the folder that holds ac_rl_2026-12-15 and bo_baseline_2026-12-15"; exit 1; fi
if [ -z "${SKIP_ENV:-}" ]; then
  module reset >/dev/null 2>&1 || true
  module load Miniforge3
  source activate "$AFM_ENV"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd bo_baseline_2026-12-15
for P in ${PROBLEMS:-3 1 2}; do
  echo "$(date) problem $P"
  python eval_bo.py --problem $P --runs ../ac_rl_2026-12-15/runs --procs ${SLURM_CPUS_PER_TASK:-16} ${BO_ARGS:-}
done
echo "$(date) done: tables in ac_rl_2026-12-15/eval_v4/compare_t*.md"
