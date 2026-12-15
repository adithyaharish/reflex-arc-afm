#!/bin/bash
# TinkerCliffs (VT ARC): ONE-TIME setup of the Python environment (~/envs/afm31_tinker).
# ARC: an environment works only on the cluster and node type it was built on, so run this
# inside a short interactive job on a100_normal_q:
#   interact --account=YOUR_ALLOCATION --partition=a100_normal_q --gres=gpu:1 -c 8 -t 1:00:00
#   (if "interact" is missing: salloc with the same options)
#   cd .../ac_rl_2026-12-15 && bash tinker/setup_tinker.sh
# Already have a venv with requirements.txt installed (the repo's README way: python -m venv .venv)?
# Then skip this script and set AFM_PYTHON=/path/to/.venv/bin/python when you submit.
set -euo pipefail
AFM_ENV=${AFM_ENV:-$HOME/envs/afm31_tinker}
cd "$(dirname "$0")/.."
module reset >/dev/null 2>&1 || true
module load Miniforge3
if [ ! -d "$AFM_ENV" ]; then
  conda create -y -p "$AFM_ENV" python=3.13
fi
source activate "$AFM_ENV"
# Same versions as every result in this package (tested with Python 3.13). The PyPI torch wheel
# for Linux includes the CUDA libraries (a few GB), so DEVICE=cuda works with this environment too.
pip install -r ../requirements.txt
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python tests/test_controller.py
# 2-minute smoke run: proves the training command works on this node (DEVICE=cuda tests the GPU path)
python train_ppo.py --task 3 --worlds v4 --limit 10 --start-json eval_v4/grid_t3_L10_v4_grains.json \
    --log-std-init -1 --steps 2048 --envs 8 --seed 0 --device "${DEVICE:-cpu}" --out runs/smoke_tinker
echo "setup OK: environment $AFM_ENV"
