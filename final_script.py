import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

from scipy.spatial.distance import pdist, squareform

df = pd.read_csv("genes_seleccionados.csv")
print(df.columns.tolist())


max_samples = 400

df_balanced = df.groupby("Organ", group_keys=False).sample(
    n=max_samples, replace=True, random_state=42
).reset_index(drop=True)


labels = df_balanced["Organ"]
X = df_balanced.drop(columns=["Patient", "Organ"])

pearson_dist = pdist(X, metric="correlation")  # 1 - Pearson correlation
dist_matrix = squareform(pearson_dist)
print("Distance matrix shape:", dist_matrix.shape)

plt.figure(figsize=(8,6))
sns.heatmap(
    dist_matrix,
    cmap="viridis",
    xticklabels=False,
    yticklabels=False
)

plt.title("Pearson Distance Matrix (1 - correlation)")
plt.xlabel("Samples")
plt.ylabel("Samples")
plt.show()

pca = PCA(n_components=50)
X_pca = pca.fit_transform(X)

print("Varianza explicada total:", np.sum(pca.explained_variance_ratio_))

tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42
)

X_tsne = tsne.fit_transform(X_pca)

plt.figure()

for organ in labels.unique():
    idx = labels == organ
    plt.scatter(
        X_tsne[idx, 0],
        X_tsne[idx, 1],
        label=organ,
        alpha=0.7
    )

plt.legend()
plt.title("t-SNE visualization of samples")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.show()

k = len(labels.unique())

kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_pca)

print("Cluster distribution:")
print(pd.Series(clusters).value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

class_names = rf.classes_

plt.figure(figsize=(8,6))
sns.heatmap(cm, 
            annot=True, 
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion Matrix")
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

importances = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 20 most important genes:")
print(importances.head(20))

importances.head(20).plot(kind="bar")
plt.title("Top 20 Important Genes")
plt.ylabel("Importance")
plt.show()
