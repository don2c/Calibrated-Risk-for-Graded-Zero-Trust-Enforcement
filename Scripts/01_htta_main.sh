#!/usr/bin/env bash
# Main HTTA results (Table 3, Section 6.1): piecewise-linear tokens, W=16, three seeds per dataset.
source scripts/common.sh
for s in 0 1 2; do
  htta --ds unsw --tag ple --ple 16 --ep1 6 --ep2 5 --seed $s
  htta --ds ddos --tag ple --ple 16 --seed $s
done
