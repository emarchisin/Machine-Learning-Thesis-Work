# Shared settings for the daily-lookback experiment (same hyperparameters as the hourly runs).
# Usage: sourced by the three scripts below. LOOKBACK is in DAYS (one row = one day).
PROJECT_NAME="lstm_project_daily"
DEVICE=0
CONFIG_NAME=config.json
MODEL_TYPE=lstm
EPOCHS=${EPOCHS:-200}
HORIZON_WINDOW=1
LABEL_LEN=12
DROPOUT=0.1
WD=0.0001
HIDDEN_FEATURE_SIZE=128
COMMON="--project_name $PROJECT_NAME --config_name $CONFIG_NAME --horizon_window $HORIZON_WINDOW \
        --device $DEVICE --max_epochs $EPOCHS --weight_decay $WD --dropout $DROPOUT --ntrials 1 \
        --label_len $LABEL_LEN --model_type $MODEL_TYPE --horizon_csv_path ./horizon_csv_${MODEL_TYPE}_daily \
        --c_out 3 --target_cols poc DO_filled secchi_m --masked_columns poc DO_filled secchi_m \
        --num_layers 2 --hidden_feature_size $HIDDEN_FEATURE_SIZE --batch_size 128 \
        --div_factor 10 --final_div_factor 1.05 --pct_start 0.3 --freq d --cross_split_history true --restore_best_val true"
