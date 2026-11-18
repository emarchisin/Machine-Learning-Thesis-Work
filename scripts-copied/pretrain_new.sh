#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 12:47:25 2026

@author: emmamarchisin
"""
PROJECT_NAME="lstm_project" #wandb project name
DEVICE=$1
CONFIG_NAME=config.json
MODEL_TYPE=lstm
LEARNING_RATE=0.001
RUN_NAME=$2

EPOCHS=200
LOOKBACK_WINDOW=24
HORIZON_WINDOW=1
LABEL_LEN=12
DROPOUT=$3
WD=$4
HIDDEN_FEATURE_SIZE=$5
SOURCE_FILENAME=$6

python -u executor.py \
       --project_name $PROJECT_NAME \
       --config_name $CONFIG_NAME \
       --run_name $RUN_NAME \
       --task_name pretrain \
       --lookback_window $LOOKBACK_WINDOW \
       --horizon_window $HORIZON_WINDOW \
       --device $DEVICE \
       --max_epochs $EPOCHS \
       --weight_decay $WD \
       --dropout $DROPOUT \
       --ntrials 1 \
       --label_len $LABEL_LEN \
       --learning_rate $LEARNING_RATE \
       --model_type $MODEL_TYPE \
       --horizon_csv_path ./horizon_csv_${MODEL_TYPE} \
       --source_filename $SOURCE_FILENAME \
       --c_out 3 \
       --target_cols poc DO_filled secchi_m \
       --masked_columns poc DO_filled secchi_m \
       --num_layers 2\
       --hidden_feature_size $HIDDEN_FEATURE_SIZE \
       --batch_size 128 \
       --max_lr 0.001 \
       --div_factor 10\
       --final_div_factor 1.05 \
       --pct_start 0.3 \

