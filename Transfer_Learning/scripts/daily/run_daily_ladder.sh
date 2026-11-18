#!/bin/bash
# Run the lookback ladder. Run from Transfer_Learning/.  Usage: bash scripts/daily/run_daily_ladder.sh 1 30 90 180
mkdir -p logs_daily
for LB in "$@"; do
  bash scripts/daily/pretrain_ML_daily.sh   $LB > logs_daily/ML_LB${LB}.log   2>&1
  bash scripts/daily/pretrain_PB_daily.sh   $LB > logs_daily/PB_LB${LB}.log   2>&1
  bash scripts/daily/finetune_KGML_daily.sh $LB > logs_daily/KGML_LB${LB}.log 2>&1
done
