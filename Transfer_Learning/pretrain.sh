PROJECT_NAME="pretrain_tf" 
DEVICE=$1
LAKE_CONFIG=$2
MODEL_TYPE=$3
LEARNING_RATE=$4
RUN_NAME=$5

EPOCHS=100
LOOKBACK_WINDOW=21
HORIZON_WINDOW=14
LABEL_LEN=7
DROPOUT=0.01
WD=0.001

python -u executor.py \
       --project_name $PROJECT_NAME \
       --config_name $LAKE_CONFIG \
       --run_name $RUN_NAME \
       --task_name pretrain \
       --lookback $LOOKBACK_WINDOW \
       --device $DEVICE \
       --max_epochs $EPOCHS \
       --weight_decay $WD \
       --dropout $DROPOUT \
       --horizon_window $HORIZON_WINDOW \
       --ntrials 1 \
       --label_len $LABEL_LEN \
       --learning_rate $LEARNING_RATE \
       --model_type $MODEL_TYPE \
       --horizon_csv_path ./horizon_csv_${MODEL} \