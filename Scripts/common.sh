#!/usr/bin/env bash
# Shared helpers. Run every script from the repository root.
set -euo pipefail
PY=${PYTHON:-python3}
htta()      { echo ">> train_htta $*";      $PY src/train_htta.py "$@" > /dev/null; }
baselines() { echo ">> train_baselines $*"; $PY src/train_baselines.py "$@"; }
