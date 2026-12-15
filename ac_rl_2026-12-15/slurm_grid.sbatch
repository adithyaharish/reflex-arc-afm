#!/bin/bash
#SBATCH --job-name=afm-grids
#SBATCH --partition=a100_normal_q
#SBATCH --account=patdmlab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15/logs/grid-%j.out
#SBATCH --error=/home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15/logs/grid-%j.err

set -euo pipefail
mkdir -p /home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15/logs
cd /home/ragul/ac_mode_3.1_code/ac_rl_2026-12-15
PY=/home/ragul/ac_mode_3.1_code/.venv/bin/python
mkdir -p eval_v4_seed10

"$PY" evaluate.py grid --task 3 --limit 10 --worlds v4 --out eval_v4_seed10/grid_t3_L10.json
"$PY" evaluate.py grid --task 1 --limit 10 --worlds v4 --out eval_v4_seed10/grid_t1_L10.json
"$PY" evaluate.py grid --task 2 --limit 40 --worlds v4 --out eval_v4_seed10/grid_t2_L40.json
