import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics.pairwise import cosine_distances
import seaborn as sns
from sklearn.linear_model import LogisticRegression
import pickle
import numpy as np
"""""
patients = pd.read_csv("adenocarcinomas.csv", index_col=0)
genes = pd.read_csv("Pan-cancer_mRNA.csv")
print(genes.head())
genes.set_index("sample", inplace=True)
genes = genes.transpose()
genes.rename(index=lambda x: x.split("-")[2], inplace=True)

df = patients.join(genes, how="left")
df.drop(columns=["CenterCode", "Source Site", "CancerType"], inplace=True)
organo = df.pop("Organ")
df["Organ"] = organo
print(df.head())
print(df.describe())
# ya estan los datos normalizados
print(((df=="" ) | (df==" ") | (df=="NaN") | (df=="None") | (df=="nan") | (df=="-")).sum().sum()) # No hay valores vacios
print((df.isna().sum() > 0).any()) # no hay ningun campo nan
df.dropna(inplace=True)
df.to_csv("genes_adenocarcinomas.csv", index=True)
"""
df = pd.read_csv("genes_adenocarcinomas.csv", index_col=0)
print(df.shape)
model = LogisticRegression(penalty='l1', solver='saga', max_iter=5000)
X = df.drop(columns=["Organ"])
y = df["Organ"]
model.fit(X, y)
coef = model.coef_
print(coef)
np.save("logistic_regression_coefficients.npy", coef)
for organo in df["Organ"].unique():
    df_organo = df[df["Organ"] == organo]
    X = df_organo.drop(columns=["Organ"])
    dist_matrix = cosine_distances(X)
    plt.figure(figsize=(8, 6))
    sns.heatmap(dist_matrix, cmap="viridis")
    plt.title(f"Matriz de Distancia Coseno - {organo}")
    plt.show()
