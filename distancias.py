import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_distances
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

# ======================
# 1️⃣ LOAD DATA
# ======================

mrna = pd.read_csv("Pan-cancer_mRNA.csv")
labels = pd.read_csv("Pan-cancer_label_num.csv")

print("Shape mRNA:", mrna.shape)
print("Shape labels:", labels.shape)

# ======================
# 2️⃣ DATA CLEANING
# ======================

# Missing values
missing_per_column = mrna.isna().sum()
print("\nMissing values per column:")
print(missing_per_column.sort_values(ascending=False).head())

print("\nTotal missing values:", mrna.isna().sum().sum())

# Remove NaNs
mrna_clean = mrna.dropna()
print("\nShape after removing NaNs:", mrna_clean.shape)

# Keep only numeric data
mrna_numeric = mrna_clean.select_dtypes(include=[np.number])
print("\nNumeric matrix shape:", mrna_numeric.shape)

# ======================
# 3️⃣ OUTLIER DETECTION (ONLY DETECT, NOT REMOVE)
# ======================

mean_vals = mrna_numeric.mean()
std_vals = mrna_numeric.std()

upper_limit = mean_vals + 3 * std_vals
lower_limit = mean_vals - 3 * std_vals

outliers_mask = (mrna_numeric > upper_limit) | (mrna_numeric < lower_limit)
outliers_count = outliers_mask.sum().sum()

print("\nTotal outlier values detected:", outliers_count)

# ======================
# 4️⃣ VISUAL CHECK (subset genes)
# ======================

subset_genes = mrna_numeric.sample(20, axis=1)

subset_genes.hist(bins=50, figsize=(15,10))
plt.suptitle("Histograms of gene expression (subset)")
plt.show()

plt.figure(figsize=(15,6))
subset_genes.boxplot(rot=90)
plt.title("Boxplot gene expression (subset)")
plt.show()

# ======================
# 5️⃣ PREPARE DATA FOR ML
# ======================

# Patients = rows, Genes = columns
mrna_ml = mrna_numeric.T
print("\nML matrix shape:", mrna_ml.shape)

# Scale data
scaler = StandardScaler()
mrna_scaled = scaler.fit_transform(mrna_ml)
print("NaNs in scaled data:", np.isnan(mrna_scaled).sum())
print("Infs in scaled data:", np.isinf(mrna_scaled).sum())


# ======================
# 6️⃣ DISTANCE MATRIX (Cosine)
# ======================

cosine_dist_matrix = cosine_distances(mrna_scaled)
print("\nCosine distance matrix shape:", cosine_dist_matrix.shape)

# ======================
# 7️⃣ PCA (Dimensionality Reduction)
# ======================

pca = PCA(n_components=50)
pca_result = pca.fit_transform(mrna_scaled)

print("NaNs in PCA:", np.isnan(pca_result).sum())
print("Infs in PCA:", np.isinf(pca_result).sum())


print("\nPCA result shape:", pca_result.shape)

# Explained variance
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Number of PCs")
plt.ylabel("Cumulative explained variance")
plt.title("Explained variance PCA")
plt.show()


# ======================
# 8️⃣ CHOOSE BEST K (Silhouette)
# ======================

silhouette_scores = []
K_range = range(2, 10)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42)
    clusters_temp = kmeans_temp.fit_predict(pca_result[:, :10])
    score = silhouette_score(pca_result[:, :10], clusters_temp)
    silhouette_scores.append(score)

plt.plot(K_range, silhouette_scores)
plt.xlabel("K")
plt.ylabel("Silhouette Score")
plt.title("Choosing K")
plt.show()

# Final K (puedes ajustar según gráfica)
k = 5

# ======================
# 9️⃣ FINAL CLUSTERING
# ======================

kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(pca_result[:, :10])

# PCA visualization
plt.figure(figsize=(8,6))
plt.scatter(pca_result[:,0], pca_result[:,1], c=clusters, s=5)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clusters in PCA space")
plt.show()

# ======================
# 🔟 t-SNE (ONLY VISUALIZATION)
# ======================

tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42
)

tsne_result = tsne.fit_transform(mrna_scaled)

plt.figure(figsize=(8,6))
plt.scatter(tsne_result[:,0], tsne_result[:,1], c=clusters, s=5)
plt.title("t-SNE visualization (colored by KMeans clusters)")
plt.show()

# ======================
# 1️⃣1️⃣ CLUSTER VS REAL CANCER LABEL
# ======================

labels_array = labels.values.flatten()
cluster_vs_label = pd.crosstab(clusters, labels_array)

print("\nCluster vs Cancer label:")
print(cluster_vs_label)
