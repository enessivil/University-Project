# K-Means Clustering on Wisconsin Breast Cancer Dataset

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/scikit--learn-KMeans_%2B_PCA-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Methodology-Leak--Free_Unsupervised-16a34a?style=flat-square" alt="Leak-Free" />
</p>

Modular, reproducible **K-Means clustering** analysis on the UCI Wisconsin Breast Cancer dataset (`683` samples, `9` cytological features), refactored into a typed Python package with automated unit tests, headless plot generation, and GitHub Actions CI.

## Key Engineering Highlights

- **Strict Data-Leakage Prevention**: Explicitly separates the `9` cytological features (`FEATURE_COLUMNS`) from `Sample code number` and the target column `Class` (`2 → 0` Benign, `4 → 1` Malignant).
- **Proper Unsupervised Evaluation**:
  - Resolves K-Means `0/1` cluster permutation invariance via optimal label alignment before reporting **Accuracy**, **Precision**, **Recall**, and **F1 Score**.
  - Evaluates `k = 2..9` using unsupervised **Silhouette Score**, **Davies-Bouldin Index**, **Elbow Inertia**, and **Adjusted Rand Index (ARI)**.
- **2D PCA Projection**: Projects standardized 9D features onto the top 2 principal components (`explained_variance_ratio_`) for faithful side-by-side comparison against ground-truth labels.
- **Headless CLI & Automated Tests**: Generates JSON metrics (`metrics.json`) and 4 high-DPI figures without blocking GUI windows; verified on every push with `unittest` in GitHub Actions.

## Project Structure

```text
├── src/kmeans_cancer/
│   ├── pipeline.py       # Leak-free loader, StandardScaler + KMeans, alignment & k-sweep
│   ├── plots.py          # Headless matplotlib visualizations (PCA, Elbow, Silhouette, Metrics)
│   └── cli.py            # CLI entrypoint (`python -m kmeans_cancer`)
├── tests/
│   └── test_pipeline.py  # Automated leakage, alignment, metric & plot unit tests
├── ntp_grup_projesi/
│   ├── breast_cancer.csv # UCI Wisconsin Breast Cancer dataset (683 rows)
│   ├── proje.py          # Backwards-compatible runner script
│   └── Figure_1*.png     # Archived university report figures
├── requirements.txt
└── pyproject.toml
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the full leak-free pipeline and save metrics + plots to ./outputs
PYTHONPATH=src python -m kmeans_cancer --output-dir outputs

# Or run via the legacy script path
python ntp_grup_projesi/proje.py --output-dir outputs

# Run unit tests
python -m unittest discover -s tests -v
```

## License

See [LICENSE](./LICENSE).
