#!/usr/bin/env python3
"""
Make daily versions of the hourly model data files for the daily-lookback experiment.

For each input file in ../../data (run from Transfer_Learning/scripts/ or pass paths):
  ME_obsdata16-24_3.csv        -> ME_obsdata16-24_3_daily.csv        (observed; ML and KGML fine-tuning)
  Lake1_emma_thesis_hourly.csv -> Lake1_emma_thesis_daily.csv        (Lake-M3 simulation; PB pretraining)

Rules
  - Day = calendar day of the timestamp as written in the file (CST, as the buoy data).
  - Every column is the daily mean of the 24 hourly values. Precipitation is already a
    rate (mm/day), so its daily mean keeps the units. DO, Secchi and POC targets become
    daily means.
  - Only complete days (24 hourly rows) are kept; the partial first and last days are dropped.
  - The 'datetime' column is the date at 00:00, so the training code parses it unchanged.
The original hourly files are not modified.
"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data"))
FILES = {"ME_obsdata16-24_3.csv": "ME_obsdata16-24_3_daily.csv",
         "Lake1_emma_thesis_hourly.csv": "Lake1_emma_thesis_daily.csv"}


def to_daily(path_in, path_out):
    df = pd.read_csv(path_in)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    day = df["datetime"].dt.normalize()
    num = df.drop(columns="datetime")
    n = num.groupby(day).size()
    daily = num.groupby(day).mean()[n == 24]
    daily.index.name = "datetime"
    daily.reset_index().to_csv(path_out, index=False)
    print(f"{os.path.basename(path_in)}: {len(df)} hours -> {len(daily)} complete days "
          f"({daily.index.min().date()} to {daily.index.max().date()}), dropped {int((n != 24).sum())} partial days"
          f" -> {os.path.basename(path_out)}")


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else DATA
    for src, dst in FILES.items():
        to_daily(os.path.join(data, src), os.path.join(data, dst))
