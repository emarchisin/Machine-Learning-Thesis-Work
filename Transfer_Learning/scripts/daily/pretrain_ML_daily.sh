#!/bin/bash
# ML: train on daily observations only.  Usage: bash scripts/daily/pretrain_ML_daily.sh 90
LOOKBACK=${1:?lookback in days}
source "$(dirname "$0")/common_args.sh"
python -u executor.py $COMMON --task_name pretrain --run_name "Daily_ML_LB${LOOKBACK}" \
       --lookback_window $LOOKBACK --learning_rate 0.001 --max_lr 0.001 \
       --source_filename "ME_obsdata16-24_3_daily.csv"
