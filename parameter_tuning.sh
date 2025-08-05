DEVICE=2

EPOCHS=100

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

# LAKE_CONFIG="took_observed.json"
# LAKE_NAME="took_observed"

# LAKE_CONFIG="fcr_modeled.json"
# LAKE_NAME="fcr_modeled"

# LAKE_CONFIG="mendota_modeled.json"
# LAKE_NAME="mendota_modeled"

# LAKE_CONFIG="sunapee_modeled.json"
# LAKE_NAME="sunapee_mdodeled"

LAKE_CONFIG="config.json"
LAKE_NAME="all_lakes"
    
# Run zero-shot on lake
python -u executor_hyperparameter_tuning.py --project_name hyper_parameter_tuning --config_name $LAKE_CONFIG --run_name "v1_${LAKE_NAME}" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS}