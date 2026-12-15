#!/bin/bash
# TinkerCliffs (VT ARC): submit EVERYTHING with one command, from the login node:
#   bash tinker/submit_tinker.sh YOUR_ALLOCATION            # problems 3, 1, 2 x seeds 0-9, then the seed picks
#   bash tinker/submit_tinker.sh YOUR_ALLOCATION 3 1        # only problems 3 and 1
# Works from any folder (it changes into ac_rl_2026-12-15). Queue: a100_normal_q.
# Options (put them before "bash"): SEEDS=0-9, STEPS=150000, TIME_P13=03:00:00, TIME_P2=06:00:00,
#   DEVICE=cpu|cuda (PPO network; default cpu), MAX_AT_ONCE=N (at most N seeds of a problem at once),
#   AFM_PYTHON=/path/to/python (a venv instead of the conda env).
set -euo pipefail
ACCOUNT=${1:?usage: bash tinker/submit_tinker.sh YOUR_ALLOCATION [problems...]}
shift
PROBLEMS=${*:-3 1 2}
SEEDS=${SEEDS:-0-9}
ARRAY=$SEEDS${MAX_AT_ONCE:+%$MAX_AT_ONCE}
export DEVICE=${DEVICE:-cpu}
cd "$(dirname "$0")/.."
mkdir -p logs runs

# start-settings grids: shipped in the zip; written first only if one is missing (e.g. a repo clone)
MISSING=""
for P in $PROBLEMS; do
  case $P in
    1) F=eval_v4/grid_t1_L10_v4_grains.json ;;
    2) F=eval_v4/grid_t2_v4_grains.json ;;
    3) F=eval_v4/grid_t3_L10_v4_grains.json ;;
    *) echo "problems must be 1, 2 or 3"; exit 1 ;;
  esac
  if [ ! -f "$F" ]; then MISSING="$MISSING $P"; fi
done
GJID=""
if [ -n "$MISSING" ]; then
  GJID=$(sbatch --parsable --account="$ACCOUNT" tinker/grid_tinker.sbatch $MISSING)
  echo "start-settings grid missing for problem(s)$MISSING: grid job $GJID runs first (a few minutes)"
fi

for P in $PROBLEMS; do
  if [ "$P" = 2 ]; then T=${TIME_P2:-06:00:00}; else T=${TIME_P13:-03:00:00}; fi
  DEP=""
  case " $MISSING " in *" $P "*) DEP="--dependency=afterok:$GJID" ;; esac
  JID=$(sbatch --parsable --account="$ACCOUNT" --array="$ARRAY" --time="$T" $DEP \
        --job-name="afm31_p${P}" tinker/train_tinker.sbatch "$P")
  PID=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterany:"$JID" \
        --job-name="afm31_pick${P}" tinker/pick_tinker.sbatch "$P")
  echo "problem $P: training job $JID (seeds $ARRAY, time limit $T each, PPO device $DEVICE); best-seed pick $PID (runs after all seeds end)"
done
echo "watch with: squeue -u \$USER     logs in: $(pwd)/logs"
