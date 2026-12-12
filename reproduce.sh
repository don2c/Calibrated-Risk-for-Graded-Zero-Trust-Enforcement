#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-results}
PY=${PYTHON:-python3}

case "$MODE" in
  results)
    "$PY" src/stats.py --quiet
    bash scripts/07_tables_figures.sh
    ;;
  smoke)
    bash tests/smoke_test.sh
    ;;
  full)
    export HTTA_DATA=${HTTA_DATA:-"$PWD/reproduced/data"}
    export HTTA_RESULTS=${HTTA_RESULTS:-"$PWD/reproduced/results/runs"}
    export HTTA_FIGURES=${HTTA_FIGURES:-"$PWD/reproduced/figures"}
    export HTTA_TABLES=${HTTA_TABLES:-"$PWD/reproduced/results/tables"}
    export HTTA_VERIFICATION=${HTTA_VERIFICATION:-"$PWD/reproduced/results/verification.json"}
    bash scripts/run_all.sh
    ;;
  *)
    echo "usage: ./reproduce.sh [results|smoke|full]" >&2
    exit 2
    ;;
esac
