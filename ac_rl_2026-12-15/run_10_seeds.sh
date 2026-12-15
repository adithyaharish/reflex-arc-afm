#!/usr/bin/env bash
set -euo pipefail

PY="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

mkdir -p eval_v4_seed10 runs/seed10

# One grid per task provides the shared best-safe start settings.
"$PY" evaluate.py grid --task 3 --limit 10 --worlds v4 --out eval_v4_seed10/grid_t3_L10.json
"$PY" evaluate.py grid --task 1 --limit 10 --worlds v4 --out eval_v4_seed10/grid_t1_L10.json
"$PY" evaluate.py grid --task 2 --limit 40 --worlds v4 --out eval_v4_seed10/grid_t2_L40.json

for seed in $(seq 0 9); do
  echo "=== task 3 seed $seed ==="
  "$PY" train_ppo.py --task 3 --worlds v4 --limit 10 \
    --start-json eval_v4_seed10/grid_t3_L10.json --log-std-init -1 \
    --steps 150000 --envs 8 --seed "$seed" --device cuda \
    --out "runs/seed10/v4_t3_L10_s${seed}"

  echo "=== task 1 seed $seed ==="
  "$PY" train_ppo.py --task 1 --worlds v4 --limit 10 \
    --start-json eval_v4_seed10/grid_t1_L10.json --log-std-init -1 \
    --steps 150000 --envs 8 --seed "$seed" --device cuda \
    --out "runs/seed10/v4_t1_L10_s${seed}"

  echo "=== task 2 seed $seed ==="
  "$PY" train_ppo.py --task 2 --worlds v4 --limit 40 \
    --start-json eval_v4_seed10/grid_t2_L40.json --log-std-init -1 \
    --steps 150000 --envs 8 --seed "$seed" --device cuda \
    --out "runs/seed10/v4_t2_L40_s${seed}"
done
