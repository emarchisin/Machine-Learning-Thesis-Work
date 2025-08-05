PROJECT_NAME="training_lstm_models" 
DEVICE=$1
LAKE_CONFIG=$2
RUN_NAME=$3
EPOCHS=100
WEIGHT_DECAY=$4
DROPOUT=$5
FEATURE_CONFIG=$6
TRIALS=5
LOOKBACK_WINDOW=21
# LAKE_CONFIG="barc_observed.json"
# LAKE_NAME="barc_observed"

# LAKE_CONFIG="cram_observed.json"
# LAKE_NAME="cram_observed"

# LAKE_CONFIG="fcr_observed.json"
# LAKE_NAME="fcr_observed"

# LAKE_CONFIG="liro_observed.json"
# LAKE_NAME="liro_observed"

# LAKE_CONFIG="prla_observed.json"
# LAKE_NAME="prla_observed"

# LAKE_CONFIG="prpo_observed.json"
# LAKE_NAME="prpo_observed"

# LAKE_CONFIG="sugg_observed.json"
# LAKE_NAME="sugg_observed"
    
# LAKE_CONFIG="fcr_modeled.json"
# LAKE_NAME="fcr_modeled"

# LAKE_CONFIG="mendota_modeled.json"
# LAKE_NAME="mendota_modeled"

# LAKE_CONFIG="sunapee_modeled.json"
# LAKE_NAME="sunapee_modeled"

# Run zero-shot on lake
# python -u executor_hyperparameter_tuning_1.py --project_name $PROJECT_NAME --config_name $LAKE_CONFIG --run_name $LAKE_NAME --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS}

python -u executor.py \
        --project_name $PROJECT_NAME \
        --config_name $LAKE_CONFIG \
        --run_name $RUN_NAME \
        --task_name train \
        --lookback $LOOKBACK_WINDOW \
        --device $DEVICE \
        --max_epochs $EPOCHS \
        --weight_decay $WEIGHT_DECAY \
        --dropout $DROPOUT \
        --flag_feature $FEATURE_CONFIG \
        --ntrials $TRIALS

# python -u executor.py --project_name $PROJECT_NAME --config_name $"fcr_observed.json" --run_name "v1_fcr_observed" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.002 --dropout 0.01 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "liro_observed.json" --run_name "v1_liro_observed" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.01 --dropout 0.01 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "prpo_observed.json" --run_name "v1_prpo_observed" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.0001 --dropout 0.0005 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "sugg_observed.json" --run_name "v1_sugg_observed" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0 --dropout 0 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "took_observed.json" --run_name "v1_took_observed" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0 --dropout 0 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "fcr_modeled.json" --run_name "v1_fcr_modeled" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.01 --dropout 0 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "mendota_modeled.json" --run_name "v1_mendota_modeled" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.0001 --dropout 0 --flag_feature Ch

# python -u executor.py --project_name $PROJECT_NAME --config_name "sunapee_modeled.json" --run_name "v1_sunapee_modeled" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0 --dropout 0.0005 --flag_feature Ch


