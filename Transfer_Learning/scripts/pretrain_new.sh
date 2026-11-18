#!/bin/bash
# Train an LSTM from randomly initialized weights (task: pretrain).
# Used for both the ML model (trained on observations) and the first stage of
# KGML (pretrained on Lake-M3 output). Run from Transfer_Learning/.
#
# Usage:
#   bash scripts/pretrain_new.sh DEVICE RUN_NAME DROPOUT WD HIDDEN SOURCE_FILENAME \
#        [MAX_LR] [LOOKBACK] [EPOCHS] [NTRIALS]
#
# Any argument left out takes the default below (the values used in the paper).
# Data files are read from ../data/.

#### Arguments ####
DEVICE=${1:-0}                                   # GPU index (CPU is used if no GPU is found)
RUN_NAME=${2:?"RUN_NAME (argument 2) is required"}
DROPOUT=${3:-0.1}
WD=${4:-0.0001}                                  # weight decay
HIDDEN_FEATURE_SIZE=${5:-128}
SOURCE_FILENAME=${6:?"SOURCE_FILENAME (argument 6) is required"}
MAX_LR=${7:-0.001}                               # peak learning rate of the one-cycle schedule
LOOKBACK_WINDOW=${8:-24}                         # hours
EPOCHS=${9:-200}
NTRIALS=${10:-1}                                 # trials use seeds 2000, 2020, 2040, ...

#### Fixed settings ####
PROJECT_NAME="lstm_project"                      # wandb project name
CONFIG_NAME=config.json                          # 60/20/20 train/validation/test split
MODEL_TYPE=lstm
HORIZON_WINDOW=1
LABEL_LEN=12
NUM_LAYERS=2
BATCH_SIZE=128
LEARNING_RATE=$MAX_LR                            # Adam starting value; the one-cycle schedule sets the actual rate

python -u executor.py \
       --project_name $PROJECT_NAME \
       --config_name $CONFIG_NAME \
       --run_name "$RUN_NAME" \
       --task_name pretrain \
       --source_filename "$SOURCE_FILENAME" \
       --lookback_window $LOOKBACK_WINDOW \
       --horizon_window $HORIZON_WINDOW \
       --label_len $LABEL_LEN \
       --device $DEVICE \
       --max_epochs $EPOCHS \
       --ntrials $NTRIALS \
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
       --c_out 3 \
       --target_cols poc DO_filled secchi_m \
       --masked_columns poc DO_filled secchi_m \
       --horizon_csv_path ./horizon_csv_${MODEL_TYPE}
