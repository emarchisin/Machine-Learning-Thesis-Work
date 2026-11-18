#!/bin/bash
# KGML: frozen daily PB encoder, decoder fine-tuned on daily observations.
# Usage: bash scripts/daily/finetune_KGML_daily.sh 90   (needs pretrain_PB_daily.sh 90 first)
LOOKBACK=${1:?lookback in days}
source "$(dirname "$0")/common_args.sh"
python -u executor.py $COMMON --task_name finetune --run_name "Daily_KGML_LB${LOOKBACK}" \
       --pretrain_run_name "Daily_PB_LB${LOOKBACK}" \
       --lookback_window $LOOKBACK --learning_rate 0.00005 --max_lr 0.0001 \
       --freeze_enc true --freeze_dec false \
       --source_filename "ME_obsdata16-24_3_daily.csv"
