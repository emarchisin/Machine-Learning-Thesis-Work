# Machine-Learning-Thesis-Work

LSTM code for the machine learning (ML) and knowledge-guided machine learning (KGML) models in:

> Marchisin, Fatemi, McAfee, Ladwig, Neog, Karpatne, and Hanson. *Lake Water Quality Predictions Across Timescales using KGML.* In prep for submission to *Water Resources Research*.

The models predict hourly dissolved oxygen (DO), particulate organic carbon (POC), and Secchi depth in Lake Mendota, Wisconsin, USA, from 2016 to 2024.

- **ML model:** an LSTM trained on observations only.
- **KGML model:** the same LSTM, pretrained on output from the process-based model Lake-M3, then fine-tuned on observations with the encoder frozen.

## Data

The model input files are published in the Environmental Data Initiative (EDI) data package that accompanies the manuscript (citation to be added). Place them in `data/`:

| File | Contents |
| --- | --- |
| `ME_obsdata16-24_4.csv` | Hourly observations and meteorology, 2016-03-21 15:00 to 2024-10-28 06:00 |
| `ME_PB_output.csv` | Hourly Lake-M3 output for the same period |

All times are Central Standard Time (UTC−6, no daylight saving). The target columns are `DO_filled`, `poc`, and `secchi_m`. All other columns except `datetime` are model inputs.

Each run splits the record into training (first 60%), validation (next 20%), and testing (last 20%) periods, set in `config/config.json`. Inputs are standardized with the mean and standard deviation of the training period.

## Requirements

Python 3.9 (tested with 3.9.23) with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Runs use a GPU if one is available and the CPU otherwise. Training is logged to [Weights & Biases](https://wandb.ai); run `wandb login` first, or `wandb offline` to log locally.

## Running the models

From `Transfer_Learning/`:

```bash
bash scripts/run_ML_KGML.sh
```

This trains, in order:

1. **ML model** (`ME_ML`) on `ME_obsdata16-24_4.csv`
2. **KGML pretrain** (`ME_KGML_pretrain`) on `ME_PB_output.csv`
3. **KGML fine-tune** (`ME_KGML_finetune`) on `ME_obsdata16-24_4.csv`, starting from the KGML pretrain weights

Each step can also be run on its own with `scripts/pretrain_new.sh` (steps 1 and 2) or `scripts/finetune_new.sh` (step 3). The arguments are described at the top of each script.

### Hyperparameters

| Hyperparameter | ML and KGML pretrain | KGML fine-tune |
| --- | --- | --- |
| Epochs | 200 | 200 |
| Lookback window (hours) | 24 | 24 |
| Horizon (hours) | 1 | 1 |
| LSTM layers | 2 | 2 |
| Hidden size | 128 | 128 |
| Batch size | 128 | 128 |
| Dropout | 0.1 | 0.1 |
| Weight decay | 0.0001 | 0.0001 |
| Maximum learning rate (one-cycle schedule) | 0.001 | 0.0001 |
| Frozen layers | none | encoder |
| Random seed | 2000 | 2000 |

## Outputs

Written inside `Transfer_Learning/`:

- `prediction_results/<run>_lstm_<task>/`: predictions for each target and split, for example `predictions_test_target_DO_filled.csv`
- `pretrain_checkpoints/` and `finetune_checkpoints/`: trained model weights
- `embeddings_by_run/`: LSTM hidden-state embeddings for each split
- `logs/`: one log file per step

## License

MIT License. See `LICENSE`.
