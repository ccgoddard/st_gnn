#!/usr/bin/env python3
"""
Generate Matplotlib figures from the JSON metrics produced by the spatial GNN
pipeline.

Expected layout:
    project/
    ├── results/
    │   ├── experiment_1/
    │   │   ├── ari_metrics.json
    │   │   ├── pca_metrics.json
    │   │   ├── gcn_metrics.json
    │   │   └── spatial_metrics.json
    │   └── experiment_2/
    │       └── ...

Figures are written to:
    results/plots/<experiment_name>/

Run from the project root:
    python src/utils/plot-results.py

Optional paths:
    python src/utils/plot-results.py --results-dir results
    python src/utils/plot-results.py --results-dir results --output-dir results/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_json(directory: Path, stem: str):
    """Load a JSON file by its expected name, allowing suffixes such as _1."""
    exact_path = directory / f"{stem}.json"

    if exact_path.exists():
        path = exact_path
    else:
        matches = sorted(directory.glob(f"{stem}*.json"))
        if not matches:
            return None
        path = matches[0]

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def plot_internal_metrics(experiment_dir: Path, output_dir: Path):
    """Compare PCA and GCN internal clustering metrics."""
    pca = load_json(experiment_dir, "pca_metrics")
    gcn = load_json(experiment_dir, "gcn_metrics")

    if pca is None or gcn is None:
        print(f"  Skipping internal metrics: PCA or GCN JSON missing.")
        return

    metric_keys = [
        ("silhouette_score", "Silhouette score"),
        ("davies_bouldin_score", "Davies–Bouldin score"),
        ("calinski_harabasz_score", "Calinski–Harabasz score"),
    ]

    methods = ["PCA", "GCN"]
    metric_data = [pca, gcn]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, metric_keys):
        values = [data.get(key, np.nan) for data in metric_data]
        ax.bar(methods, values)
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        for index, value in enumerate(values):
            if np.isfinite(value):
                ax.text(index, value, f"{value:.3g}", ha="center", va="bottom")

    fig.suptitle("Internal clustering metrics: PCA vs GCN")
    fig.tight_layout()
    fig.savefig(output_dir / "internal_clustering_metrics.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def plot_ari_metrics(experiment_dir: Path, output_dir: Path):
    """Compare PCA and GCN ARI scores against each reference annotation."""
    ari_data = load_json(experiment_dir, "ari_metrics")

    if ari_data is None:
        print("  Skipping ARI plot: ari_metrics JSON missing.")
        return

    results = ari_data.get("results", [])
    annotations = list(dict.fromkeys(
        item.get("reference_annotation") for item in results
        if item.get("reference_annotation") is not None
    ))

    if not annotations:
        print("  Skipping ARI plot: no reference annotation results found.")
        return

    methods = ["PCA + K-means", "GCN + K-means"]
    x = np.arange(len(annotations))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    for offset, method in [(-width / 2, methods[0]), (width / 2, methods[1])]:
        values = []
        for annotation in annotations:
            match = next(
                (item["ari"] for item in results
                 if item.get("reference_annotation") == annotation
                 and item.get("clustering_method") == method),
                np.nan,
            )
            values.append(match)

        bars = ax.bar(x + offset, values, width, label=method)
        ax.bar_label(bars, fmt="%.3f", padding=3)

    ax.set_title("Agreement with SPIRAL reference annotations")
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_xticks(x)
    ax.set_xticklabels(annotations)
    ax.axhline(0, linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "ari_comparison.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def plot_spatial_metrics(experiment_dir: Path, output_dir: Path):
    """Compare spatial summary metrics, cluster Moran's I, and cluster sizes."""
    spatial = load_json(experiment_dir, "spatial_metrics")

    if spatial is None:
        print("  Skipping spatial plots: spatial_metrics JSON missing.")
        return

    methods = [method for method in ("PCA", "GCN") if method in spatial]
    if not methods:
        print("  Skipping spatial plots: PCA/GCN sections not found.")
        return

    # Summary metrics: FNSC and mean Moran's I.
    summary_metrics = [
        ("fnsc", "FNSC"),
        ("mean_morans_i", "Mean Moran's I"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (key, title) in zip(axes, summary_metrics):
        values = [spatial[method].get(key, np.nan) for method in methods]
        bars = ax.bar(methods, values)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.suptitle("Spatial coherence summary")
    fig.tight_layout()
    fig.savefig(output_dir / "spatial_summary_metrics.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    # Cluster-level Moran's I and cluster sizes.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for method in methods:
        cluster_morans = spatial[method].get("cluster_morans_i", {})
        if cluster_morans:
            cluster_ids = sorted(cluster_morans, key=lambda value: int(value))
            moran_values = [cluster_morans[key] for key in cluster_ids]
            axes[0].plot(cluster_ids, moran_values, marker="o", label=method)

    axes[0].set_title("Moran's I by cluster")
    axes[0].set_xlabel("Cluster")
    axes[0].set_ylabel("Moran's I")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Grouped bars make differences in cluster sizes easy to compare.
    all_cluster_ids = sorted(
        set().union(*[
            set(spatial[method].get("cluster_sizes", {}).keys())
            for method in methods
        ]),
        key=lambda value: int(value),
    )
    x = np.arange(len(all_cluster_ids))
    width = 0.8 / max(len(methods), 1)

    for index, method in enumerate(methods):
        sizes = spatial[method].get("cluster_sizes", {})
        values = [sizes.get(cluster_id, 0) for cluster_id in all_cluster_ids]
        offset = (index - (len(methods) - 1) / 2) * width
        axes[1].bar(x + offset, values, width, label=method)

    axes[1].set_title("Cluster sizes")
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Number of spots")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(all_cluster_ids)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "cluster_spatial_metrics.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def find_experiments(results_dir: Path):
    """Return experiment directories, excluding the generated plots folder."""
    return sorted(
        path for path in results_dir.iterdir()
        if path.is_dir() and path.name != "plots"
    )


def main():
    project_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description="Plot spatial GNN pipeline metrics from JSON files."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=project_root / "results",
        help="Directory containing one subdirectory per experiment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure output directory (default: <results-dir>/plots).",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    output_root = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else results_dir / "plots"
    )

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    experiments = find_experiments(results_dir)
    if not experiments:
        print(f"No experiment subdirectories found in {results_dir}")
        return

    for experiment_dir in experiments:
        output_dir = output_root / experiment_dir.name
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Plotting experiment: {experiment_dir.name}")
        plot_internal_metrics(experiment_dir, output_dir)
        plot_ari_metrics(experiment_dir, output_dir)
        plot_spatial_metrics(experiment_dir, output_dir)

    print(f"\nFigures saved under: {output_root}")


if __name__ == "__main__":
    main()
