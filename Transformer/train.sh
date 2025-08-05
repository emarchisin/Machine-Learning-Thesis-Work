PROJECT_NAME="transformer_runs" 
DEVICE=$1
LAKE_CONFIG=$2
RUN_NAME=$3
EPOCHS=100
WEIGHT_DECAY=0.001
DROPOUT=0.01
TRIALS=5
HORIZON_WINDOW=14
LOOKBACK_WINDOW=21
LABEL_LEN=7
LEARNING_RATE=1e-6

python -u executor.py \
        --project_name $PROJECT_NAME \
        --config_name $LAKE_CONFIG \
        --run_name $RUN_NAME \
        --task_name train \
        --lookback $LOOKBACK_WINDOW \
        --device $DEVICE \
        --max_epochs ${EPOCHS} \
        --weight_decay $WEIGHT_DECAY \
        --dropout $DROPOUT \
        --horizon_window $HORIZON_WINDOW \
        --ntrials $TRIALS \
        --label_len $LABEL_LEN \
        --learning_rate $LEARNING_RATE