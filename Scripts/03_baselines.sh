#!/usr/bin/env bash
# Baselines (Tables 3-4, Section 6.2): LR, RF, XGBoost, MLP, CNN-BiLSTM. Seed 0.
source scripts/common.sh
baselines --ds unsw
baselines --ds ddos
