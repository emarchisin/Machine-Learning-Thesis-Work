#!/bin/bash
# Zero-shot each PB pretraining seed (trials 0-3) on the OBSERVED data.
# Same settings as zero_shot_new.sh; only the checkpoint and run name change.
# Run from Transfer_Learning/:   bash scripts/zero_shot_trials.sh
#
# Outputs per trial t:
#   embeddings_by_run/lstm_embeddings_PBpre_zeroshot_trial{t}..._test.npy   <- observed test period
#   prediction_results/PBpre_zeroshot_trial{t}_lstm_zeroshot/
# No seed changes needed: zero-shot is inference only (eval mode, no dropout),
# so the output depends only on the checkpoint.

PROJECT_NAME="lstm_project"
DEVICE=0
MODEL_TYPE=lstm
LOOKBACK_WINDOW=24
HORIZON_WINDOW=1
LABEL_LEN=12
DROPOUT=0.1
SOURCE_FILENAME="ME_obsdata16-24_3.csv"
CONFIG_NAME="config_zeroshot.json"
CKPT_DIR="./pretrain_checkpoints/Local_run_PBpre-trial_lstm_pretrain"

for TRIAL in 0 1 2 3; do
    CKPT_PATH="${CKPT_DIR}/ckpt_latest_trial_${TRIAL}.pth"
    RUN_NAME="PBpre_zeroshot_trial${TRIAL}"

    if [ ! -f "$CKPT_PATH" ]; then
        echo "Missing checkpoint: $CKPT_PATH -- skipping"
        continue
    fi
    echo "=== Zero-shot trial ${TRIAL}: ${CKPT_PATH} ==="

    python -u executor.py \
           --project_name $PROJECT_NAME \
           --config_name $CONFIG_NAME \
           --run_name $RUN_NAME \
           --task_name zeroshot \
           --ckpt_path $CKPT_PATH \
           --lookback_window $LOOKBACK_WINDOW \
           --horizon_window $HORIZON_WINDOW \
           --device $DEVICE \
           --max_epochs 200 \
           --dropout $DROPOUT \
           --ntrials 1 \
           --label_len $LABEL_LEN \
           --learning_rate 0.001 \
           --model_type $MODEL_TYPE \
           --horizon_csv_path ./horizon_csv_${MODEL_TYPE} \
           --source_filename "$SOURCE_FILENAME" \
           --c_out 3 \
           --target_cols poc DO_filled secchi_m \
           --masked_columns poc DO_filled secchi_m \
           --num_layers 2 \
           --hidden_feature_size 128 \
           --batch_size 128 \
        || { echo "Trial ${TRIAL} failed"; exit 1; }
done
echo "Done. Test-period embeddings:"
ls embeddings_by_run/ | grep PBpre_zeroshot | grep _test
