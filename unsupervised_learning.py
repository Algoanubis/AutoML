import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


# =============================================================================
# 1. K-MEANS CLUSTERING
# =============================================================================
def train_kmeans_model(X, n_clusters=3):
    # 1. Input validation
    row_count = len(X)
    if n_clusters < 2:
        raise ValueError("Number of clusters (k) must be at least 2.")
    if row_count <= n_clusters:
        raise ValueError(
            f"Number of clusters ({n_clusters}) must be less than the number of rows ({row_count})."
        )

    # 2. Pipeline and model training
    # StandardScaler is required because K-Means is distance-based.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
    ])
    labels = pipeline.fit_predict(X)

    # 3. Compute evaluation metrics
    # Silhouette score is calculated on the scaled feature space.
    X_scaled = pipeline.named_steps["scaler"].transform(X)
    kmeans_model = pipeline.named_steps["model"]

    sil_score = round(float(silhouette_score(X_scaled, labels)), 4)
    inertia_val = round(float(kmeans_model.inertia_), 2)

    # Count how many rows fall into each cluster
    unique_clusters, counts = np.unique(labels, return_counts=True)
    cluster_distribution = {}
    for cluster_id, count in zip(unique_clusters, counts):
        cluster_distribution[f"Cluster {int(cluster_id)}"] = int(count)

    metrics = {
        "Silhouette": sil_score,
        "Inertia": inertia_val,
        "Cluster_Counts": cluster_distribution,
        "n_clusters": n_clusters,
    }

    return metrics, pipeline, labels


# =============================================================================
# 2. ISOLATION FOREST (ANOMALY DETECTION)
# =============================================================================
def train_isolation_forest(X, contamination=0.05):
    # 1. Input validation
    if contamination != "auto":
        if not (0.0 < float(contamination) <= 0.5):
            raise ValueError(
                "Contamination (anomaly ratio) must be between 0 and 0.5, or 'auto'."
            )

    # 2. Pipeline and model training
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
        )),
    ])
    pipeline.fit(X)

    # Predictions: 1 -> Normal, -1 -> Anomaly
    labels = pipeline.predict(X)
    anomaly_scores = pipeline.decision_function(X)

    # 3. Compute evaluation metrics
    total_rows = len(labels)
    anomaly_count = int(np.sum(labels == -1))
    normal_count = int(np.sum(labels == 1))
    anomaly_ratio = round((anomaly_count / total_rows) * 100, 2)

    mean_score = round(float(np.mean(anomaly_scores)), 4)
    min_score = round(float(np.min(anomaly_scores)), 4)

    metrics = {
        "Total_Rows": total_rows,
        "Anomaly_Count": anomaly_count,
        "Normal_Count": normal_count,
        "Anomaly_Ratio": anomaly_ratio,
        "Mean_Score": mean_score,
        "Min_Score": min_score,
    }

    return metrics, pipeline, labels