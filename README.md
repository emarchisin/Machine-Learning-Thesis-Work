# Predicting Chlorophyll Dynamics using Deep Learning Techniques

## Description

In the face of accelerating climate change and increasing environmental challenges, the ability to forecast chlorophyll concentrations in aquatic ecosystems has never been more critical. This project aims to leverage the power of state-of-the-art deep learning algorithms to provide reliable predictions of chlorophyll levels in various water bodies.

Chlorophyll, a key indicator of phytoplankton biomass, plays a crucial role in understanding aquatic health and productivity. Traditional methods of chlorophyll monitoring and prediction often suffer from data scarcity, limiting their accuracy and generalizability. Our project addresses these limitations by integrating transfer learning techniques, which can effectively utilize available data and generalize across diverse lake systems.

The primary research focus is on understanding the influence of input drivers in chlorophyll prediction and exploring the impact of transfer learning to address challenges such as data scarcity and generalizability across different lake systems. By doing so, we aim to enhance the model's performance and applicability in diverse aquatic environments.

## Getting started:

### Prerequisites

Prerequisites that are necessary to run the project.

- Python 3.9.12
- Pytorch (https://pytorch.org/get-started/locally/)
- Required libraries listed in `requirements.txt`
```bash
pip install -r requirements.txt
```
- an account in Weights and Biases (WANDB) (https://wandb.ai/home). While running the notebook, you maybe prompted to enter the WANDB username


## Directory Structure

│── config <br>
│ │── \<lake\>.json <br>
│── data <br>
│ │── TransferLearningData.csv <br>
│── LSTM <br>
│ │── executor.py <br>
│ │── model.py <br>
│ │── run_all.sh <br>
│ │── utils.py <br>
│ │── executor_hyperparameter_tuning_2.py <br>
│ │── plot_forecasting.ipynb <br>
│ │── horizon_csv <br>
│ │ │── \<prediction\>.csv <br>
│ │── train_checkpoints <br>
│ │ │── \<lake\> <br>
│ │ │ │── ckpt_latest.pth <br>
│── Transformer <br>
│ │── train.sh <br>
│ │── utility.py <br>
│ │── utils <br>
│ │ │── masking.py <br>
│ │ │── metrics.py <br>
│ │ │── timefeatures.py <br>
│ │ │── tools.py <br>
│ │── layers <br>
│ │ │── Embed.py <br>
│ │ │── SelfAttention_Family.py <br>
│ │ │── Transformer_EncDec.py <br>
│── Transfer_Learning <br>
│ │── finetune.sh <br>
│ │── pretrain.sh <br>
│ │── zero_shot.sh <br>
│ │── trainer.py <br>
│ │── pretrain_checkpoints <br>
│ │── finetune_checkpoints <br>
│── requirements.txt <br>
│── README.md <br>

## File Definitions

### config
- **\<lake\>.json**: Contain the list of lakes to be trained on along with train-val-test fractions
  - `barc_observed.json`: Example config file.<br>
  ```json
    {
        "train_lakes": ["BARC_observed"],
        "train_fractions": [0.7],
        "val_lakes": ["BARC_observed"],
        "val_fractions": [0.0],
        "test_lakes": ["BARC_observed"],
        "test_fractions": [0.3]
    }
  ```

### LSTM
- **executor.py**: Main script to run the project.
- **model.py**: Model code
- **run_all.sh**: Script to run executor with the required parameters
- **utils.py**: Utility functions.
- **executor_hyperparameter_tuning_2.py**: Code for performing hyper-parameter tuning
- **\<prediction\>.csv**: output of model inference. RMSE for t+n day ahead predictions with STD
- **plot_forecasting.ipynb**: Code to plot variation of RMSE w.r.t prediction window size

### Transformer
- Most of the code files are same as LSTM. Following are the extra files
- **/utils**: Contain utility files related to early stopping, transferring model weights, etc.
- **/layers**: Contain files for Transformer Model Layers

### Transfer_Learning
- **finetune.sh**: Script for fine-tuning a model
- **pretrain.sh**: Script for pre-training a model
- **zero_shot.sh**: Script for performing zero-shot inference
- **trainer.py**: Contain code for model initialization and perform training
- **pretrain_checkpoints**: Folder where pretrain ckpts are stored. Each checkpoint will be stored under a folder having the same name as the run name (specified during the run)
- **finetune_checkpoints**: Directory where fine-tuned ckpts would be stored

## Running Instructions

### Running LSTM model
#### Train an individual lake model
- Go to the LSTM/ directory. Run the following: <br>
`python -u executor.py --project_name <PROJECT_NAME> --config_name <LAKE_JSON> --run_name <RUN_NAME> --task_name <name_of_task> --lookback <LOOKBACK_WINDOW> --device <GPU_DEVICE> --max_epochs <TRAIN_EPOCHS> --weight_decay <WEIGHT_DECAY_VAL> --dropout <DROPOUT_VAL> --flag_feature <FEATURE_CONFIG_FLAG> --ntrials $TRIALS`

- PROJECT_NAME: Name of the project in Weights and Biases (where all run logs would be stored)
- LAKE_JSON: Lake that needs to be run. ***For training on multiple lakes, just update the json being passed, to contain the list of all the lakes along with their corresponding train and test fractions. Create a custom json for training on any subset of lakes***
- RUN_NAME: Name of the run in Weights and Biases
- name_of_task: train or evaluate (evaluate is not currently used, so just keep it train)
- LOOKBACK_WINDOW: Size of the lookback(past) window
- GPU_DEVICE: GPU device index
- TRAIN_EPOCHS: Number of training epochs
- WEIGHT_DECAY_VAL: Amount of weight decay to apply
- DROPOUT_VAL: Amount of dropout to apply
- FEATURE_CONFIG_FLAG: We have the following flags 
```
F: We exclude all features/variates and consider only Chlorophyll as input feature

Ch: We exclude Chlorophyll and consider rest of the features/variates as input features

None: All features (including Chlorophyll) are considered as input to the model
```
- TRIALS: Number of different runs/trials. Each time, we have a different random seed initialization<br>

- - Example: <br>
`python -u executor.py --project_name "LAKE_PROJECT" --config_name "cram_observed.json" --run_name "v1_cram_observed" --task_name "train" --lookback 21 --device 0 --max_epochs 100 --weight_decay 0.01 --dropout 0.002 --flag_feature Ch`

#### Running multiple models at once
- Specify the required (static) parameters in 'run_all.sh'. Run multiple bash scripts simultaneously (in different terminals), each time supplying lake specific information, as shown below <br>
`bash run_all.sh <device> <lake_config> <run_name> <weight_decay> <dropout> <feature_config>` <br>
- - Example <br>
`bash run_all.sh 0 cram_observed.json cram_observed 0.001 0.01 Ch`

### Running Transformer model
#### Train an individual lake model
- Go to the Transformer/ folder and run the following (similar to above):<br>
`python -u executor.py --project_name $PROJECT_NAME --config_name $LAKE_CONFIG --run_name $RUN_NAME --task_name train --lookback $LOOKBACK_WINDOW --device $DEVICE --max_epochs ${EPOCHS} --weight_decay $WEIGHT_DECAY --dropout $DROPOUT --horizon_window $HORIZON_WINDOW --ntrials $TRIALS --label_len $LABEL_LEN --learning_rate $LEARNING_RATE `
        
- LABEL_LEN: Initialization parameter of decoder. We want to feed the decoder with some (a small portion) of the past data for it to be able to make prediction for the first time-step in the future. <br>
- - Example: <br>
`python -u executor.py --project_name "LAKE_PROJECT_TF" --config_name "cram_observed.json" --run_name "v1_cram_observed" --task_name "train" --lookback 21 --device 0 --max_epochs 100 --weight_decay 0.01 --dropout 0.002 --horizon_window 14 --ntrials --label_len 7 --learning_rate 1e-6` <br>

#### Running multiple models at once
- Specify the required (static) parameters in 'train.sh'. Run multiple bash scripts simultaneously (in different terminals), each time supplying lake specific information, as shown below <br>
`bash train.sh <device> <lake_config> <run_name>` <br>
- - Example <br>
`bash run_all.sh 0 cram_observed.json cram_observed`

### Running Transfer Learning experiments
- Prepare the required lake config jsons (lakes we want the model to be pre-trained/fine-tuned/zero-shot on)
#### Pre-train
`bash pretrain.sh <device> <lake_config> <model_type> <learning_rate> <run_name>` (Useful for scheduling multiple runs simultaneous)<br>
**OR** <br>
`python -u executor.py --project_name <PROJECT_NAME> --config_name <LAKE_CONFIG> --run_name <RUN_NAME> --task_name <TASK_NAME> --lookback <LOOKBACK_WINDOW> --device <DEVICE> --max_epochs <EPOCHS> --weight_decay <WD> --dropout <DROPOUT> --horizon_window <HORIZON_WINDOW> --ntrials <TRIALS> --label_len <LABEL_LEN> --learning_rate <LEARNING_RATE> --model_type <MODEL_TYPE> --horizon_csv_path <OUTPUT_PATH>` <br>
- MODEL_TYPE: lstm or transformer
- OUTPUT_PATH: path to where the output horizon_csv files are going to be stored. Specify different folders for different model, for ex. horizon_csv_lstm and horizon_csv_transformer <br>
- TASK_NAME: pretrain, finetune or zeroshot
- - Example: <br>
`python -u executor.py --project_name "transfer_learning" --config_name simulated_lakes.json --run_name pretrain_sim_lakes --task_name pretrain --lookback 21 --device 1 --max_epochs 100 --weight_decay 0.001 --dropout 0.01 --horizon_window 14 --ntrials 1 --label_len 7 --learning_rate 1e-3 --model_type lstm --horizon_csv_path ./horizon_csv_lstm` <br>

#### Fine-tune
`bash finetune.sh <device> <lake_config> <model_type> <learning_rate> <run_name> <pretrain_run_name>` <br>
**OR** <br>
`python -u executor.py --project_name <PROJECT_NAME> --config_name <LAKE_CONFIG> --run_name <RUN_NAME> --task_name <TASK_NAME> --lookback <LOOKBACK_WINDOW> --device <DEVICE> --max_epochs <EPOCHS> --weight_decay <WD> --dropout <DROPOUT> --horizon_window <HORIZON_WINDOW> --ntrials <TRIALS> --label_len <LABEL_LEN> --learning_rate <LEARNING_RATE> --model_type <MODEL_TYPE> --freeze_enc <FREEZE_ENC> --freeze_dec <FREEZE_DEC> --model_type $MODEL horizon_csv_path <OUTPUT_PATH>` <br>
- FREEZE_ENC: whether to freeze encoder or not. true or false <br>
- FREEZE_DEC: whether to freeze decoder or not. true or false <br>
- - Example: <br>
`python -u executor.py --project_name $PROJECT_NAME --config_name cram_observed.json --run_name finetune_cram_linear_prob_SCARCE_${MODEL}_obs --task_name finetune --pretrain_run_name pretrain_sim_lakes_${MODEL}_pretrain --lookback 21 --device $DEVICE --max_epochs $EPOCHS --weight_decay 0.001 --dropout 0.01 --horizon_window 14 --ntrials 5 --label_len 7 --learning_rate 1e-6 --freeze_enc true --freeze_dec true --model_type $MODEL --horizon_csv_path ./horizon_csv_${MODEL}` <br>

#### Zero-shot
`bash zero_shot.sh <device> <lake_config> <model_type> <learning_rate> <run_name> <pretrain_run_name>` <br>
- - Example:
`bash zero_shot.sh 1 fcr_observed.json transformer 1e-6 zeroshot_fcr_transformer_obs pretrain_sim_lakes_transformer_pretrain`
