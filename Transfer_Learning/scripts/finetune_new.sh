#!/bin/bash
# Fine-tune a pretrained LSTM on observations (second stage of KGML).
# Loads pretrain_checkpoints/<PRETRAIN_RUN_NAME>_lstm_pretrain/ckpt_latest.pth,
# so run scripts/pretrain_new.sh on the Lake-M3 output first. Run from Transfer_Learning/.
#
# Usage:
#   bash scripts/finetune_new.sh DEVICE RUN_NAME SOURCE_FILENAME PRETRAIN_RUN_NAME \
#        [MAX_LR] [FREEZE_ENC] [FREEZE_DEC] [DROPOUT] [WD] [EPOCHS]
#
# Any argument left out takes the default below (the values used in the paper).
# Architecture settings (layers, hidden size, lookback) must match the pretrained model.

#### Arguments ####
DEVICE=${1:-0}
RUN_NAME=${2:?"RUN_NAME (argument 2) is required"}
SOURCE_FILENAME=${3:?"SOURCE_FILENAME (argument 3) is required"}
PRETRAIN_RUN_NAME=${4:?"PRETRAIN_RUN_NAME (argument 4) is required"}   # RUN_NAME given to pretrain_new.sh
MAX_LR=${5:-0.0001}                              # peak learning rate of the one-cycle schedule
FREEZE_ENC=${6:-true}
FREEZE_DEC=${7:-false}
DROPOUT=${8:-0.1}
WD=${9:-0.0001}
EPOCHS=${10:-200}

#### Fixed settings (must match the pretrained model) ####
PROJECT_NAME="lstm_project"
CONFIG_NAME=config.json
MODEL_TYPE=lstm
LOOKBACK_WINDOW=24
HORIZON_WINDOW=1
LABEL_LEN=12
NUM_LAYERS=2
HIDDEN_FEATURE_SIZE=128
BATCH_SIZE=128
LEARNING_RATE=0.00005                            # Adam starting value; the one-cycle schedule sets the actual rate

python -u executor.py \
       --project_name $PROJECT_NAME \
       --config_name $CONFIG_NAME \
       --run_name "$RUN_NAME" \
       --task_name finetune \
       --pretrain_run_name "$PRETRAIN_RUN_NAME" \
       --source_filename "$SOURCE_FILENAME" \
       --lookback_window $LOOKBACK_WINDOW \
       --horizon_window $HORIZON_WINDOW \
       --label_len $LABEL_LEN \
       --device $DEVICE \
       --max_epochs $EPOCHS \
       --ntrials 1 \
       --model_type $MODEL_TYPE \
       --num_layers $NUM_LAYERS \
       --hidden_feature_size $HIDDEN_FEATURE_SIZE \
       --batch_size $BATCH_SIZE \
       --dropout $DROPOUT \
       --weight_decay $WD \
       --learning_rate $LEARNING_RATE \
       --max_lr $MAX_LR \
       --div_factor 10 \
       --final_div_factor 1.05 \
       --pct_start 0.3 \
       --freeze_enc $FREEZE_ENC \
       --freeze_dec $FREEZE_DEC \
       --c_out 3 \
       --target_cols poc DO_filled secchi_m \
       --masked_columns poc DO_filled secchi_m \
       --horizon_csv_path ./horizon_csv_${MODEL_TYPE}
