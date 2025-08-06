PROJECT_NAME="pretrain_tf" 
DEVICE=0
LAKE_CONFIG=config.json
MODEL_TYPE=lstm
LEARNING_RATE=0.001
RUN_NAME="test_lstm"

EPOCHS=1
LOOKBACK_WINDOW=24
HORIZON_WINDOW=1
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
       --horizon_csv_path ./horizon_csv_${MODEL_TYPE} \
       --source_filename "mendota_observed.csv"



PRETRAIN_RUN_NAME="${RUN_NAME}_${MODEL_TYPE}_pretrain"

python -u executor.py \
       --project_name $PROJECT_NAME \
       --config_name $LAKE_CONFIG \
       --run_name $RUN_NAME \
       --task_name zeroshot \
       --pretrain_run_name $PRETRAIN_RUN_NAME \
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
       --horizon_csv_path ./horizon_csv_${MODEL_TYPE} \
       --source_filename "mendota_observed.csv"