#!/usr/bin/env bash
# A-ABAC replay over the time-ordered test streams (Table 5, Figure 4) and parameter sensitivity (Section 7.3).
source scripts/common.sh
$PY src/aabac.py unsw ple
$PY src/aabac.py ddos ple
$PY src/aabac_sensitivity.py
