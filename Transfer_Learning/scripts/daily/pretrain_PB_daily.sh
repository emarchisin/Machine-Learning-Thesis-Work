#!/bin/bash
# PB encoder: pretrain on the daily Lake-M3 simulation.  Usage: bash scripts/daily/pretrain_PB_daily.sh 90
LOOKBACK=${1:?lookback in days}
source "$(dirname "$0")/common_args.sh"
python -u executor.py $COMMON --task_name pretrain --run_name "Daily_PB_LB${LOOKBACK}" \
       --lookback_window $LOOKBACK --learning_rate 0.001 --max_lr 0.001 \
       --source_filename "Lake1_emma_thesis_daily.csv"
