#!/usr/bin/env bash
# Build the CICDDoS2019 subsets from the official CSVs, then all model inputs.
source scripts/common.sh
$PY src/validate_raw_data.py
$PY src/sample_cicddos2019.py --day 0311 --mode exact
$PY src/sample_cicddos2019.py --day 0112 --mode exact
$PY src/prep.py unsw ddos
$PY src/prep.py ddosx
