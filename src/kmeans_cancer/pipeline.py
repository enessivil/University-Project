"""Core data loading, clustering, alignment, and evaluation logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
)

TARGET_COLUMN = "Class"
# UCI Wisconsin Breast Cancer convention: 2 = Benign (0), 4 = Malignant (1)
CLASS_MAPPING: dict[int, int] = {2: 0, 4: 1}


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    tn: int
    fp: int
    fn: int


@dataclass(frozen=True)
class KSweepEntry:
    k: int
    inertia: float
    silhouette: float
    davies_bouldin: float
    adjusted_rand_index: float


@dataclass(frozen=True)
class ExperimentResult:
    sample_count: int
    feature_count: int
    benign_count: int
    malignant_count: int
    binary_metrics: BinaryMetrics
    silhouette_k2: float
    davies_bouldin_k2: float
    adjusted_rand_index_k2: float
    best_k_by_silhouette: int
    k_sweep: list[KSweepEntry]

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "feature_count": self.feature_count,
            "benign_count": self.benign_count,
            "malignant_count": self.malignant_count,
            "binary_metrics": asdict(self.binary_metrics),
            "silhouette_k2": self.silhouette_k2,
            "davies_bouldin_k2": self.davies_bouldin_k2,
            "adjusted_rand_index_k2": self.adjusted_rand_index_k2,
            "best_k_by_silhouette": self.best_k_by_silhouette,
            "k_sweep": [asdict(entry) for entry in self.k_sweep],
        }


def load_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load dataset strictly separating cytological features (X) from Class target (y).

    Prevents data leakage by excluding both 'Sample code number' and 'Class' from X.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in (*FEATURE_COLUMNS, TARGET_COLUMN) if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    x_df = df.loc[:, list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    # Median imputation if any '?' values exist in raw UCI splits
    for col in FEATURE_COLUMNS:
        if x_df[col].isna().any():
            x_df[col] = x_df[col].fillna(x_df[col].median())

    raw_target = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)
    unknown = set(raw_target.unique()) - set(CLASS_MAPPING.keys())
    if unknown:
        raise ValueError(f"Unexpected target labels in '{TARGET_COLUMN}': {sorted(unknown)}")

    y_binary = raw_target.map(CLASS_MAPPING).to_numpy(dtype=int)
    return x_df, y_binary


def align_binary_clusters(cluster_labels: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    """Resolve K-Means 0/1 label permutation invariance via optimal agreement."""
    clusters = np.asarray(cluster_labels, dtype=int)
    truth = np.asarray(true_labels, dtype=int)
    if clusters.shape != truth.shape:
        raise ValueError("cluster_labels and true_labels must have the same shape")

    direct_acc = np.mean(clusters == truth)
    flipped = 1 - clusters
    flipped_acc = np.mean(flipped == truth)
    return flipped if flipped_acc > direct_acc else clusters


def evaluate_binary_clustering(true_labels: np.ndarray, aligned_preds: np.ndarray) -> BinaryMetrics:
    """Compute binary classification metrics for aligned K=2 cluster assignments."""
    y_true = np.asarray(true_labels, dtype=int)
    y_pred = np.asarray(aligned_preds, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = max(1, tp + tn + fp + fn)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return BinaryMetrics(
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def run_kmeans_experiment(
    x_df: pd.DataFrame,
    y_true: np.ndarray,
    k_values: Iterable[int] = range(2, 10),
    random_state: int = 42,
) -> tuple[ExperimentResult, dict[str, np.ndarray]]:
    """Run standardized K-Means clustering (k=2) plus unsupervised k-sweep diagnostics."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    x_values = x_df.to_numpy(dtype=float)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_values)

    # Primary unsupervised K=2 clustering
    kmeans_2 = KMeans(n_clusters=2, init="k-means++", n_init="auto", random_state=random_state)
    raw_labels_2 = kmeans_2.fit_predict(x_scaled)
    aligned_labels_2 = align_binary_clusters(raw_labels_2, y_true)

    binary_metrics = evaluate_binary_clustering(y_true, aligned_labels_2)
    sil_2 = round(float(silhouette_score(x_scaled, aligned_labels_2)), 4)
    db_2 = round(float(davies_bouldin_score(x_scaled, aligned_labels_2)), 4)
    ari_2 = round(float(adjusted_rand_score(y_true, aligned_labels_2)), 4)

    # Sweep k values using genuine unsupervised metrics + ARI
    sweep: list[KSweepEntry] = []
    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=random_state)
        labels = model.fit_predict(x_scaled)
        sweep.append(
            KSweepEntry(
                k=int(k),
                inertia=round(float(model.inertia_), 2),
                silhouette=round(float(silhouette_score(x_scaled, labels)), 4),
                davies_bouldin=round(float(davies_bouldin_score(x_scaled, labels)), 4),
                adjusted_rand_index=round(float(adjusted_rand_score(y_true, labels)), 4),
            )
        )

    best_k = max(sweep, key=lambda item: item.silhouette).k if sweep else 2

    # 2D PCA projection for faithful cluster visualization
    pca = PCA(n_components=2, random_state=random_state)
    x_pca = pca.fit_transform(x_scaled)

    result = ExperimentResult(
        sample_count=int(len(y_true)),
        feature_count=int(x_values.shape[1]),
        benign_count=int(np.sum(y_true == 0)),
        malignant_count=int(np.sum(y_true == 1)),
        binary_metrics=binary_metrics,
        silhouette_k2=sil_2,
        davies_bouldin_k2=db_2,
        adjusted_rand_index_k2=ari_2,
        best_k_by_silhouette=best_k,
        k_sweep=sweep,
    )

    artifacts = {
        "x_raw": x_values,
        "x_pca": x_pca,
        "pca_variance": pca.explained_variance_ratio_,
        "aligned_labels_2": aligned_labels_2,
        "y_true": y_true,
    }
    return result, artifacts
