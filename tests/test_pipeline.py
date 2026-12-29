"""Unit tests for the leak-free Breast Cancer K-Means pipeline."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kmeans_cancer.pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    align_binary_clusters,
    evaluate_binary_clustering,
    load_dataset,
    run_kmeans_experiment,
)

DATASET_PATH = REPO_ROOT / "ntp_grup_projesi" / "breast_cancer.csv"
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class TestDatasetAndMetrics(unittest.TestCase):
    def test_feature_columns_prevent_target_and_id_leakage(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 9)
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)
        self.assertNotIn("Sample code number", FEATURE_COLUMNS)

    def test_load_dataset_returns_clean_features_and_binary_labels(self) -> None:
        x_df, y_true = load_dataset(DATASET_PATH)
        self.assertEqual(len(x_df), 683)
        self.assertEqual(list(x_df.columns), list(FEATURE_COLUMNS))
        self.assertFalse(x_df.isna().any().any())
        self.assertEqual(set(np.unique(y_true).tolist()), {0, 1})

    def test_align_binary_clusters_resolves_inverted_labels(self) -> None:
        truth = np.array([0, 0, 0, 1, 1, 1])
        inverted = np.array([1, 1, 1, 0, 0, 0])
        aligned = align_binary_clusters(inverted, truth)
        np.testing.assert_array_equal(aligned, truth)

    def test_evaluate_binary_clustering_metrics_exact(self) -> None:
        truth = np.array([0, 0, 1, 1, 1])
        preds = np.array([0, 1, 1, 1, 0])
        m = evaluate_binary_clustering(truth, preds)
        self.assertEqual((m.tp, m.tn, m.fp, m.fn), (2, 1, 1, 1))
        self.assertAlmostEqual(m.accuracy, 0.6, places=4)
        self.assertAlmostEqual(m.precision, 2 / 3, places=4)
        self.assertAlmostEqual(m.recall, 2 / 3, places=4)
        self.assertAlmostEqual(m.f1, 2 / 3, places=4)


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
class TestKMeansExperiment(unittest.TestCase):
    def test_unsupervised_kmeans_reaches_high_accuracy_without_leakage(self) -> None:
        x_df, y_true = load_dataset(DATASET_PATH)
        result, artifacts = run_kmeans_experiment(x_df, y_true, k_values=range(2, 7), random_state=42)

        self.assertEqual(result.feature_count, 9)
        self.assertEqual(result.best_k_by_silhouette, 2)
        self.assertGreater(result.binary_metrics.accuracy, 0.92)
        self.assertGreater(result.silhouette_k2, 0.5)
        self.assertGreater(result.adjusted_rand_index_k2, 0.75)
        self.assertEqual(len(result.k_sweep), 5)

        if HAS_MATPLOTLIB:
            from kmeans_cancer.plots import generate_plots

            with tempfile.TemporaryDirectory() as tmpdir:
                paths = generate_plots(result, artifacts, tmpdir, show=False)
                self.assertEqual(len(paths), 4)
                for p in paths:
                    self.assertTrue(p.is_file() and p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
