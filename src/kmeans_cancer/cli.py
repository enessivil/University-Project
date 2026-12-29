"""Command-line entrypoint for the Breast Cancer K-Means analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import load_dataset, run_kmeans_experiment
from .plots import generate_plots


def build_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    default_csv = repo_root / "ntp_grup_projesi" / "breast_cancer.csv"

    parser = argparse.ArgumentParser(
        prog="kmeans-cancer",
        description="Leak-free K-Means clustering analysis on the Wisconsin Breast Cancer dataset.",
    )
    parser.add_argument("--data", type=Path, default=default_csv, help="Path to breast_cancer.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for plots and JSON report")
    parser.add_argument("--max-k", type=int, default=9, help="Maximum cluster count k for sweep (>= 2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib plots")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_k < 2:
        raise ValueError("--max-k must be >= 2")

    x_df, y_true = load_dataset(args.data)
    result, artifacts = run_kmeans_experiment(
        x_df,
        y_true,
        k_values=range(2, args.max_k + 1),
        random_state=args.seed,
    )

    m = result.binary_metrics
    print(f"Samples: {result.sample_count} (Benign={result.benign_count}, Malignant={result.malignant_count})")
    print(f"Features (leak-free): {result.feature_count}")
    print(
        f"K=2 Aligned -> Accuracy={m.accuracy:.4f} | Precision={m.precision:.4f} "
        f"| Recall={m.recall:.4f} | F1={m.f1:.4f} | ARI={result.adjusted_rand_index_k2:.4f}"
    )
    print(
        f"Unsupervised K=2 -> Silhouette={result.silhouette_k2:.4f} | "
        f"Davies-Bouldin={result.davies_bouldin_k2:.4f} | Best k (Silhouette)={result.best_k_by_silhouette}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "metrics.json"
    report_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"Saved metrics report -> {report_path}")

    if not args.no_plots:
        paths = generate_plots(result, artifacts, args.output_dir, show=args.show)
        for p in paths:
            print(f"Saved plot -> {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
