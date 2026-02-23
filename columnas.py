import numpy as np
import pandas as pd

v = np.load("logistic_regression_coefficients.npy")
selected = np.where(np.any(v != 0, axis=0))[0]
print(f"Genes seleccionados por regresión logística: {len(selected)}")
df = pd.read_csv("genes_adenocarcinomas.csv", index_col=0)
selected_genes = df.columns[selected]
df = df[list(selected_genes) + ["Organ"]].copy()
df.to_csv("genes_seleccionados.csv", index=True)
