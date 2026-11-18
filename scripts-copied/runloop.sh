#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 12:48:46 2026

@author: emmamarchisin
"""

#!/bin/bash

mkdir -p logs
#$1 GPU, $2 Run_name, $3 dropout, $4 wd, $5 hf size

#~~~~~~~~~~ML only~~~~~~~~~
#HF test
#bash scripts/pretrain_new.sh 0 "L2_h64_do005"  0.05 0.0     64  > logs/L2_h64_do005.log 2>&1 &
#bash scripts/pretrain_new.sh 1 "L2_h128_do005" 0.05 0.0     128 > logs/L2_h128_do005.log 2>&1 &
#bash scripts/pretrain_new.sh 2 "L2_h256_do005" 0.05 0.0     256 > logs/L2_h256_do005.log 2>&1 &
#bash scripts/pretrain_new.sh 3 "L2_h512_do005" 0.05 0.0     512 > logs/L2_h512_do005.log 2>&1 &

# baseline
#bash scripts/pretrain_new.sh 7 "L2_h128_base" 0 0 128 > logs/L2_h128_base.log 2>&1 &

# dropout sensitivity
#bash scripts/pretrain_new.sh 1 "L2_h128_do001" 0.01 0 128 > logs/L2_h128_do001.log 2>&1 &
#bash scripts/pretrain_new.sh 2 "L2_h128_do005" 0.05 0 128 > logs/L2_h128_do005.log 2>&1 &
#bash scripts/pretrain_new.sh 3 "L2_h128_do01"  0.1  0 128 > logs/L2_h128_do01.log 2>&1 &

# weight decay sensitivity (with dropout = 0.05)
#bash scripts/pretrain_new.sh 4 "L2_h128_do005_wd1e5" 0.05 0.00001 128 > logs/L2_h128_do005_wd1e5.log 2>&1 &
#bash scripts/pretrain_new.sh 5 "L2_h128_do005_wd5e5" 0.05 0.00005 128 > logs/L2_h128_do005_wd5e5.log 2>&1 &
#bash scripts/pretrain_new.sh 6 "L2_h128_do005_wd1e4" 0.05 0.0001 128 > logs/L2_h128_do005_wd1e4.log 2>&1 &

#finetuning wd and dropout
bash scripts/pretrain_new.sh 3 "T_L2_h128_do01_wd1e4.2" 0.1 0.0001 128 > logs/T_L2_h128_do01_wd1e4.2.log 2>&1 &
#bash scripts/pretrain_new.sh 5 "L2_h128_do01_wd5e5" 0.1 0.00005 128 > logs/L2_h128_do01_wd5e5.log 2>&1 &
#bash scripts/pretrain_new.sh 6 "L2_h128_do01_wd1e5" 0.1 0.00001 128 > logs/L2_h128_do01_wd1e5.log 2>&1 &

#~~~~~~~~~~KGML pretain only~~~~~~~~~
#bash scripts/pretrain_new.sh 6 "PB.L2_h128_do01_wd1e4" 0.1 0.0001 128 > logs/PB.L2_h128_do01_wd1e4.log 2>&1 &

#KGML 
#bash scripts/finetune_new.sh "KGML.LR.0001_ETDF.2" > logs/KGML.LR.0001_EFDF.2.log 2>&1 &