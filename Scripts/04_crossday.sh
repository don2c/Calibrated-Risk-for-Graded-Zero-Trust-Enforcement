#!/usr/bin/env bash
# Cross-day CICDDoS2019 test (train 12 January, test 11 March; Portmap unseen; Section 7.4). Seed 0.
source scripts/common.sh
htta --ds ddosx --tag ple --ple 16
htta --ds ddosx --tag pleW1 --ple 16 --W 1 --reuse_enc ple
baselines --ds ddosx --only RF,XGB,CNNBiLSTM
