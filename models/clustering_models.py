# models/clustering_models.py

import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import numpy as np

PLOT_DIR = 'static/plots'
os.makedirs(PLOT_DIR, exist_ok=True)

def kmeans_clustering(file_path, n_clusters=5):
    """Perform KMeans Clustering and return visualization + silhouette score."""
    df = pd.read_csv(file_path)
    X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

    sc = StandardScaler()
    X_scaled = sc.fit_transform(X)

    # KMeans model
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    silhouette = silhouette_score(X_scaled, labels)

    # Plot Clusters
    plt.figure(figsize=(7, 5))
    plt.scatter(X_scaled[:, 0], X_scaled[:, 2], c=labels, cmap='rainbow', s=50)
    plt.title(f'K-Means Clusters (k={n_clusters})')
    plt.xlabel('Age (Standardized)')
    plt.ylabel('Spending Score (Standardized)')

    plot_path = os.path.join(PLOT_DIR, 'kmeans_clusters.png')
    plt.savefig(plot_path)
    plt.close()

    results = {
        "algorithm": f"K-Means (k={n_clusters})",
        "num_clusters": len(np.unique(labels)),
        "silhouette_score": round(silhouette, 4),
        "plot_path": plot_path
    }

    return results


def dbscan_clustering(file_path, eps=0.5, min_samples=5):
    """Perform DBSCAN clustering and return visualization + cluster info."""
    df = pd.read_csv(file_path)
    X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

    sc = StandardScaler()
    X_scaled = sc.fit_transform(X)

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)

    num_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # Plot clusters
    plt.figure(figsize=(7, 5))
    plt.scatter(X_scaled[:, 0], X_scaled[:, 2], c=labels, cmap='rainbow', s=50)
    plt.title(f'DBSCAN Clusters (eps={eps}, min_samples={min_samples})')
    plt.xlabel('Age (Standardized)')
    plt.ylabel('Spending Score (Standardized)')

    plot_path = os.path.join(PLOT_DIR, 'dbscan_clusters.png')
    plt.savefig(plot_path)
    plt.close()

    # Silhouette score if possible
    if num_clusters > 1:
        silhouette = silhouette_score(X_scaled, labels)
    else:
        silhouette = np.nan

    results = {
        "algorithm": "DBSCAN",
        "num_clusters": num_clusters,
        "silhouette_score": round(silhouette, 4) if not np.isnan(silhouette) else "N/A",
        "plot_path": plot_path
    }

    return results
