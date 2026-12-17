#!/usr/bin/env bash
# Starts offline tests if called with no arguments. No automatic key lookup or installs.
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then py=.venv/bin/python; fi
mode="${1:-test}"
if (( $# )); then shift; fi
case "$mode" in
  quick|full|transfer|balanced)
    exec "$py" p5.py validate --plan "$mode" "$@" ;;
  *)
    exec "$py" p5.py "$mode" "$@" ;;
esac
