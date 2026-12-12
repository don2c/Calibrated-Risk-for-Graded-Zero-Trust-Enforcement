#!/usr/bin/env bash
# Feature-noise and missing-feature robustness (Section 7.4), seed statistics, bootstrap CIs and McNemar tests (Section 6.4).
source scripts/common.sh
$PY src/robustness.py unsw
$PY src/stats.py
