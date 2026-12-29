"""Headless-safe publication-grade visualizations for K-Means analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .pipeline import ExperimentResult, FEATURE_COLUMNS


def generate_plots(
    result: ExperimentResult,
    artifacts: dict[str, np.ndarray],
    output_dir: str | Path,
    show: bool = False,
) -> list[Path]:
    """Generate and save 4 diagnostic plots cleanly without blocking headless CI."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    x_raw = artifacts["x_raw"]
    x_pca = artifacts["x_pca"]
    pca_var = artifacts["pca_variance"]
    aligned = artifacts["aligned_labels_2"]
    y_true = artifacts["y_true"]

    # 1. Per-feature cluster means (leak-free 9 cytological features)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    idx = np.arange(len(FEATURE_COLUMNS))
    width = 0.36
    means_benign = [float(np.mean(x_raw[aligned == 0, i])) for i in range(len(FEATURE_COLUMNS))]
    means_malignant = [float(np.mean(x_raw[aligned == 1, i])) for i in range(len(FEATURE_COLUMNS))]

    ax.bar(idx - width / 2, means_benign, width, label="Cluster 0 (Benign)", color="#2563eb")
    ax.bar(idx + width / 2, means_malignant, width, label="Cluster 1 (Malignant)", color="#dc2626")
    ax.set_xticks(idx)
    ax.set_xticklabels(FEATURE_COLUMNS, rotation=32, ha="right", fontsize=9)
    ax.set_ylabel("Mean Feature Value (1-10 scale)")
    ax.set_title("K-Means Cluster Feature Means (Leak-Free 9 Cytological Features)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    p1 = out / "cluster_feature_means.png"
    fig.savefig(p1, dpi=150)
    saved.append(p1)
    if show:
        plt.show()
    plt.close(fig)

    # 2. 2D PCA projection: K-Means vs Ground Truth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    pc1_pct = pca_var[0] * 100
    pc2_pct = pca_var[1] * 100

    for label, name, color in [(0, "Benign", "#2563eb"), (1, "Malignant", "#dc2626")]:
        m_pred = aligned == label
        m_true = y_true == label
        ax1.scatter(x_pca[m_pred, 0], x_pca[m_pred, 1], c=color, label=name, alpha=0.65, s=26)
        ax2.scatter(x_pca[m_true, 0], x_pca[m_true, 1], c=color, label=name, alpha=0.65, s=26)

    ax1.set_title(f"K-Means Clusters (Aligned Acc: {result.binary_metrics.accuracy:.1%})")
    ax2.set_title("Ground Truth Labels")
    for ax in (ax1, ax2):
        ax.set_xlabel(f"PC1 ({pc1_pct:.1f}% variance)")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
    ax1.set_ylabel(f"PC2 ({pc2_pct:.1f}% variance)")
    fig.tight_layout()
    p2 = out / "pca_clusters_vs_truth.png"
    fig.savefig(p2, dpi=150)
    saved.append(p2)
    if show:
        plt.show()
    plt.close(fig)

    # 3. Elbow (Inertia) + Silhouette Score sweep for k=2..9
    ks = [e.k for e in result.k_sweep]
    inertias = [e.inertia for e in result.k_sweep]
    silhouettes = [e.silhouette for e in result.k_sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(ks, inertias, marker="o", color="#0f172a", linewidth=2)
    ax1.set_title("Elbow Method (Within-Cluster Inertia)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(ks, silhouettes, marker="s", color="#ea580c", linewidth=2)
    ax2.axvline(result.best_k_by_silhouette, color="#16a34a", linestyle="--", alpha=0.8, label=f"Best k={result.best_k_by_silhouette}")
    ax2.set_title("Silhouette Score Across k")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score (higher is better)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()
    fig.tight_layout()
    p3 = out / "k_selection_curves.png"
    fig.savefig(p3, dpi=150)
    saved.append(p3)
    if show:
        plt.show()
    plt.close(fig)

    # 4. Evaluation metrics summary
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "Adjusted Rand"]
    metric_vals = [
        result.binary_metrics.accuracy,
        result.binary_metrics.precision,
        result.binary_metrics.recall,
        result.binary_metrics.f1,
        result.adjusted_rand_index_k2,
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.bar(metric_names, metric_vals, color=["#2563eb", "#0891b2", "#16a34a", "#ea580c", "#7c3aed"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("K-Means (k=2) Clustering Evaluation Summary")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    fig.tight_layout()
    p4 = out / "evaluation_metrics.png"
    fig.savefig(p4, dpi=150)
    saved.append(p4)
    if show:
        plt.show()
    plt.close(fig)

    return saved
