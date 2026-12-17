#!/usr/bin/env bash
# One-command launcher.   bash run.sh quick    (5 tips, a few minutes)
#                         bash run.sh full     (15 tips)
# Extra options go after the mode, e.g.  bash run.sh full --images --out my_results
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-quick}"
shift || true
if [ -z "${AFM_TWIN_KEY:-}" ] && [[ " $* " != *" --key-file "* ]] && [[ " $* " != *" --help "* ]] && [[ " $* " != *" -h "* ]]; then
  echo "Set your key first:   export AFM_TWIN_KEY=afm_...    (or add: --key-file /path/to/key.txt)"
  exit 1
fi
PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating ./.venv and installing numpy, scipy, requests (needs internet, about a minute)"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi
case "$MODE" in
  quick) exec .venv/bin/python p5_force_spectroscopy.py --quick "$@" ;;
  full)  exec .venv/bin/python p5_force_spectroscopy.py "$@" ;;
  *) echo "usage: bash run.sh quick|full [--images] [--out DIR] [--key-file FILE] [--max-wait-min N]"; exit 1 ;;
esac
