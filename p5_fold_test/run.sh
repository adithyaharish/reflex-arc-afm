#!/usr/bin/env bash
# bash run.sh quick   (6 images, about 10 minutes)      bash run.sh full   (15 images, about 25 minutes)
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
  quick) exec .venv/bin/python p5_fold_test.py --n 6 "$@" ;;
  full)  exec .venv/bin/python p5_fold_test.py --n 15 "$@" ;;
  *) echo "usage: bash run.sh quick|full [--n N] [--seed S] [--out DIR] [--key-file FILE]"; exit 1 ;;
esac
