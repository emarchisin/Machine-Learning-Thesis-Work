#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

#python t-sne-EM.py

emb = np.load("prediction_results/Embeddings/ML-lstm_embeddings.npy")
print(emb.shape)
df=pd.read_csv('../data/ME_obsdata16-24_3.csv')
N = len(df)
train_end = int(0.6 * N)
val_end = int(0.8 * N)

df_test = df.iloc[val_end:].reset_index(drop=True)
df_test = df_test.iloc[:len(emb)].reset_index(drop=True)
#print(len(df_test), len(emb))

# PCA first
pca = PCA(n_components=50)
emb_pca = pca.fit_transform(emb)

# t-SNE
tsne = TSNE(n_components=2, perplexity=30)
emb_2d = tsne.fit_transform(emb_pca)

plt.figure(figsize=(8,8))
plt.scatter(emb_2d[:,0], emb_2d[:,1], c=df_test["DO_filled"], s=3,
    alpha=0.5, cmap="viridis")
plt.colorbar(label="Dissolved Oxygen")
plt.show()
# plt.savefig("tsne_DO.png", dpi=300)
# plt.close()

plt.figure(figsize=(8,8))
plt.scatter(emb_2d[:,0], emb_2d[:,1], c=df_test["poc"], s=3,
    alpha=0.5, cmap="plasma")
plt.colorbar(label="POC")
plt.show()
# plt.savefig("tsne_POC.png", dpi=300)
# plt.close()

plt.figure(figsize=(8,8))
plt.scatter(emb_2d[:,0], emb_2d[:,1], c=df_test["secchi_m"], s=3,
    alpha=0.5, cmap="cividis")
plt.colorbar(label="Secchi depth (m)")
plt.show()
# plt.savefig("tsne_secchi.png", dpi=300)
# plt.close()

plt.figure(figsize=(8,8))
plt.scatter(emb_2d[:,0], emb_2d[:,1], c=df_test["Water_Temp_filled"], s=3,
    alpha=0.5, cmap="viridis")
plt.colorbar(label="Water Temperature")
plt.show()
# plt.savefig("tsne_wtemp.png", dpi=300)
# plt.close()

df_test["datetime"] = pd.to_datetime(df_test["datetime"], format="ISO8601")
df_test["day_of_year"] = df_test["datetime"].dt.dayofyear

plt.figure(figsize=(8,8))
plt.scatter(
    emb_2d[:,0],
    emb_2d[:,1],
    c=df_test["day_of_year"],
    cmap="twilight",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Day of Year")
# plt.savefig("tsne_time.png", dpi=300)
# plt.close()


df_test["hour"] = df_test["datetime"].dt.hour
plt.figure(figsize=(8,8))
plt.scatter(
    emb_2d[:,0],
    emb_2d[:,1],
    c=df_test["hour"],
    cmap="twilight",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Hour of Day")
plt.savefig("tsne_hour.time.png", dpi=300)
plt.close()

import umap

reducer = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    random_state=42
)

emb_umap = reducer.fit_transform(emb)

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["day_of_year"],
    cmap="twilight",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Day of Year")
plt.savefig("umap_time.png", dpi=300)
plt.close()

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["DO_filled"],
    cmap="viridis",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Dissolved Oxygen")
plt.savefig("umap_do.png", dpi=300)
plt.close()

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["hour"],
    cmap="twilight",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Hour of Day")
plt.savefig("umap_hour.png", dpi=300)
plt.close()

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["poc"],
    cmap="plasma",
    s=3,
    alpha=0.5
)
plt.colorbar(label="POC")
plt.savefig("umap_poc.png", dpi=300)
plt.close()

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["secchi_m"],
    cmap="cividis",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Secchi Depth (m)")
plt.savefig("umap_secchi.png", dpi=300)
plt.close()

plt.figure(figsize=(7,7))
plt.scatter(
    emb_umap[:,0],
    emb_umap[:,1],
    c=df_test["Water_Temp_filled"],
    cmap="viridis",
    s=3,
    alpha=0.5
)
plt.colorbar(label="Water Temperature")
plt.savefig("umap_wtemp.png", dpi=300)
plt.close()

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

variables = [
   'Air_Temperature_celsius',
          'Shortwave_Radiation_Downwelling_wattPerMeterSquared',
          'Longwave_Radiation_Downwelling_wattPerMeterSquared',
          'Relative_Humidity_percent',
          'Ten_Meter_Elevation_Wind_Speed_meterPerSecond',
          'Precipitation_millimeterPerDay',
          'Surface_Level_Barometric_Pressure_pascal', 'secchi_m', 'tp_ugL',
          'Water_Temp_filled', 'DO_filled', 'poc', 'day_of_year']

for v in variables:
    
    y = df_test[v].values
    
    mask = ~np.isnan(y)
    
    X_clean = emb[mask]
    y_clean = y[mask]
    
    model = LinearRegression()
    model.fit(X_clean, y_clean)
    
    y_pred = model.predict(X_clean)
    
    ML_embed_r2=[v, r2_score(y_clean, y_pred)]
    print(v, r2_score(y_clean, y_pred))

    


