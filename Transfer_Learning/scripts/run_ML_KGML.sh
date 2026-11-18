#!/bin/bash
# Train the ML and KGML models reported in the manuscript.
# Run from Transfer_Learning/:   bash scripts/run_ML_KGML.sh
#
# Input files (in ../data/):
#   ME_obsdata16-24_4.csv   observations and meteorology, hourly, CST
#   ME_PB_output.csv        Lake-M3 output, hourly, CST
#
# The three steps run one after another; fine-tuning needs the KGML pretrain checkpoint.
# Hyperparameters are written out in full here; see pretrain_new.sh and finetune_new.sh
# for what each argument is.

set -e
mkdir -p logs

OBS_FILE="ME_obsdata16-24_4.csv"
PB_FILE="ME_PB_output.csv"
DEVICE=0

#### ML model ####
# Trained on observations only.
#                        device  run name          dropout wd      hidden source
bash scripts/pretrain_new.sh $DEVICE "ME_ML"            0.1     0.0001  128    "$OBS_FILE" \
     > logs/ME_ML.log 2>&1

#### KGML pretrain ####
# Same architecture and hyperparameters, trained on Lake-M3 output.
bash scripts/pretrain_new.sh $DEVICE "ME_KGML_pretrain" 0.1     0.0001  128    "$PB_FILE" \
     > logs/ME_KGML_pretrain.log 2>&1

#### KGML fine-tune ####
# Starts from the KGML pretrain weights; encoder frozen, decoder and output layer updated.
#                         device  run name           source       pretrained run      max lr   freeze enc/dec
bash scripts/finetune_new.sh $DEVICE "ME_KGML_finetune" "$OBS_FILE" "ME_KGML_pretrain" 0.0001   true  false \
     > logs/ME_KGML_finetune.log 2>&1

echo "Done. Predictions are in prediction_results/, checkpoints in pretrain_checkpoints/ and finetune_checkpoints/."
