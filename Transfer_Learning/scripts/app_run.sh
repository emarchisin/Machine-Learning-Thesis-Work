#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 12:49:53 2026

@author: emmamarchisin
"""

#Application section scripts

#ML

#base bash scripts/pretrain_new.sh 6 "L2_h128_do005_wd1e4" 0.05 0.0001 128 "SOURCE_FILENAME" > logs/L2_h128_do005_wd1e4.log 2>&1 &
#h
#normal ML run 

#d
#bash scripts/pretrain_new.sh 0 "D.L2_h128_do005_wd1e4" 0.05 0.0001 128 "ME_obsdata16-24_novar.d.csv" > logs/D.L2_h128_do005_wd1e4.log 2>&1 &
#w
#bash scripts/pretrain_new.sh 1 "W.L2_h128_do005_wd1e4" 0.05 0.0001 128 "ME_obsdata16-24_novar.w.csv" > logs/W.L2_h128_do005_wd1e4.log 2>&1 &
#m
#bash scripts/pretrain_new.sh 2 "M.L2_h128_do005_wd1e4" 0.05 0.0001 128 "ME_obsdata16-24_novar.m.csv" > logs/M.L2_h128_do005_wd1e4.log 2>&1 &
#y
#bash scripts/pretrain_new.sh 3 "Y.L2_h128_do005_wd1e4" 0.05 0.0001 128 "ME_obsdata16-24_novar.y.csv" > logs/Y.L2_h128_do005_wd1e4.log 2>&1 &

#KGML
#pretrain checkpoint PB.L2_h128_do01_wd1e4

#d
bash scripts/finetune_new.sh 6 "D.KGML.LR.0001" "ME_obsdata16-24_novar.d.csv" > logs/D.KGML.LR.0001.log 2>&1 &
#w
bash scripts/finetune_new.sh 6 "W.KGML.LR.0001" "ME_obsdata16-24_novar.w.csv" > logs/W.KGML.LR.0001.log 2>&1 &
#m
#bash scripts/finetune_new.sh 6 "M.KGML.LR.0001" "ME_obsdata16-24_novar.m.csv" > logs/M.KGML.LR.0001.log 2>&1 &
#y
#bash scripts/finetune_new.sh 6 "Y.KGML.LR.0001" "ME_obsdata16-24_novar.y.csv" > logs/Y.KGML.LR.0001.log 2>&1 &