PROJECT_NAME="test_transfer_learning" 
DEVICE=$1

EPOCHS=100

python -u executor.py --project_name $PROJECT_NAME --config_name "cram_observed.json" --run_name "train_scratch_cram_obs_lstm" --task_name train --lookback 21 --device $DEVICE --max_epochs ${EPOCHS} --weight_decay 0.001 --dropout 0.0005 --horizon_window 14 --ntrials 5