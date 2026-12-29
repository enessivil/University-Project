# K-Means Clustering on Breast Cancer Dataset

<p>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-KMeans-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Analysis-Unsupervised_ML-0f172a?style=flat-square" alt="Unsupervised ML" />
</p>

University Machine Learning group project applying **K-Means clustering** (`scikit-learn`) to the Breast Cancer dataset (`breast_cancer.csv`) to group cytological samples into benign (*iyi huylu*) and malignant (*kötü huylu*) clusters and evaluate clustering performance against ground-truth labels.

## Overview

- **Features Analyzed**: `Clump Thickness`, `Uniformity of Cell Size`, `Uniformity of Cell Shape`, `Marginal Adhesion`, `Single Epithelial Cell Size`, `Bare Nuclei`, `Bland Chromatin`, `Normal Nucleoli`, `Mitoses`, and `Class`.
- **Pipeline**:
  1. Loads `ntp_grup_projesi/breast_cancer.csv` with `pandas` and fits an initial 2-cluster `KMeans` model to compare per-feature cluster means.
  2. Standardizes features via `StandardScaler` and compares `k-means++` cluster assignments against ground-truth labels on 2D scatter plots.
  3. Measures point distances to benign/malignant centroids (`kmeans.transform`).
  4. Sweeps `k = 2..9` using a `StandardScaler + KMeans` pipeline and evaluates **Accuracy**, **Precision**, **Recall**, and **F1 Score**.

## Visual Outputs

| Feature Means per Cluster | K-Means vs. Ground Truth | Evaluation Metrics |
| :---: | :---: | :---: |
| <img src="./ntp_grup_projesi/Figure_1.png" alt="Cluster feature means" width="280" /> | <img src="./ntp_grup_projesi/Figure_1.1.png" alt="K-Means vs actual labels" width="280" /> | <img src="./ntp_grup_projesi/Figure_1.4.png" alt="Classification metrics" width="280" /> |

## Project Structure

```text
ntp_grup_projesi/
├── proje.py                      # Main K-Means training, evaluation & visualization script
├── breast_cancer.csv             # Dataset
├── Figure_1.png ... Figure_1.4.png  # Generated matplotlib figures
└── Proje-Sonuc-Raporu-Formu.docx # Project result report (Turkish)
```

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib
cd ntp_grup_projesi
python proje.py
```

## License

See [LICENSE](./LICENSE) for details.
