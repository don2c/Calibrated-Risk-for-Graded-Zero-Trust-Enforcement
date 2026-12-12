#!/usr/bin/env bash
# Full reproduction, in order. The training runs took about 5 hours in total on 2 CPU cores (see README).
set -euo pipefail
for s in 00_prepare_data 01_htta_main 02_ablations 03_baselines 04_crossday 05_aabac 06_robustness_stats 07_tables_figures; do
  echo "==== $s ===="; bash scripts/$s.sh
done
