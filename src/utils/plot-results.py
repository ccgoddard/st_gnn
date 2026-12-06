#!/usr/bin/env python3
"""
Generate one combined figure of PCA-versus-GCN difference heatmaps.

The heatmaps use:
  - ARI against the SPIRAL "region" reference annotation
  - Silhouette score
  - Davies-Bouldin score
  - Calinski-Harabasz score
  - FNSC
  - Mean Moran's I

Rows represent the number of clusters and columns represent k (number of
neighbours). Each cell is GCN minus PCA. Positive values therefore favour GCN
for metrics where larger is better; for Davies-Bouldin, negative values favour
GCN because lower is better.

If multiple experiment directories share the same k and cluster count (for
example, different random seeds), values are averaged before calculating the
difference.

Expected experiment directory contents:
  ari_metrics.json
  pca_metrics.json
  gcn_metrics.json
  spatial_metrics.json
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_json(directory: Path, stem: str):
    """Load an expected JSON file, allowing suffixes such as _1."""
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


def parse_experiment_parameters(experiment_name: str):
    """Extract k and cluster count from an experiment directory name."""
    k_match = re.search(r"(?:^|_)k(\d+)(?:_|$)", experiment_name)
    clusters_match = re.search(r"(?:^|_)clusters(\d+)(?:_|$)", experiment_name)
    if not k_match or not clusters_match:
        return None
    return int(k_match.group(1)), int(clusters_match.group(1))


def extract_scalar_metrics(experiment_dir: Path):
    """Return scalar metric values for PCA and GCN from one experiment."""
    metrics = {}

    # ARI: deliberately retain only the broader "region" annotation.
    ari_data = load_json(experiment_dir, "ari_metrics")
    if ari_data is not None:
        for item in ari_data.get("results", []):
            if item.get("reference_annotation") != "region":
                continue
            method_name = item.get("clustering_method", "")
            method = "PCA" if method_name.startswith("PCA") else (
                "GCN" if method_name.startswith("GCN") else None
            )
            if method is not None:
                try:
                    metrics[(method, "ari_region")] = float(item["ari"])
                except (KeyError, TypeError, ValueError):
                    pass

    # Internal clustering metrics are stored in separate PCA and GCN files.
    internal_metrics = {
        "silhouette_score": "silhouette",
        "davies_bouldin_score": "davies_bouldin",
        "calinski_harabasz_score": "calinski_harabasz",
    }
    for method in ("PCA", "GCN"):
        data = load_json(experiment_dir, f"{method.lower()}_metrics")
        if data is None:
            continue
        for json_key, metric_name in internal_metrics.items():
            try:
                metrics[(method, metric_name)] = float(data[json_key])
            except (KeyError, TypeError, ValueError):
                pass

    # Spatial summary metrics are stored under PCA and GCN keys.
    spatial = load_json(experiment_dir, "spatial_metrics")
    if spatial is not None:
        for method in ("PCA", "GCN"):
            if method not in spatial:
                continue
            for json_key, metric_name in (
                ("fnsc", "fnsc"),
                ("mean_morans_i", "mean_morans_i"),
            ):
                try:
                    metrics[(method, metric_name)] = float(
                        spatial[method][json_key]
                    )
                except (KeyError, TypeError, ValueError):
                    pass

    return metrics


def collect_metric_data(experiments):
    """Collect metric observations across all experiment directories."""
    observations = []
    for experiment_dir in experiments:
        parameters = parse_experiment_parameters(experiment_dir.name)
        if parameters is None:
            print(
                f"Skipping '{experiment_dir.name}': directory name does not "
                "contain both k<number> and clusters<number>."
            )
            continue

        k_value, cluster_count = parameters
        metrics = extract_scalar_metrics(experiment_dir)
        for (method, metric), value in metrics.items():
            observations.append({
                "k": k_value,
                "clusters": cluster_count,
                "method": method,
                "metric": metric,
                "value": value,
                "experiment": experiment_dir.name,
            })
    return observations


def plot_metric_difference_heatmaps(experiments, output_dir: Path):
    """Create one 2x3 figure containing all GCN-minus-PCA metric heatmaps."""
    observations = collect_metric_data(experiments)
    if not observations:
        print("No metric data found; skipping difference heatmaps.")
        return

    data = pd.DataFrame(observations)
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_info = {
        "ari_region": ("Region ARI", True),
        "silhouette": ("Silhouette score", True),
        "davies_bouldin": ("Davies–Bouldin score", False),
        "calinski_harabasz": ("Calinski–Harabasz score", True),
        "fnsc": ("FNSC", True),
        "mean_morans_i": ("Mean Moran's I", True),
    }

    # Establish one common grid so every panel has identical x/y coordinates.
    all_k = sorted(data["k"].unique())
    all_clusters = sorted(data["clusters"].unique())
    if not all_k or not all_clusters:
        print("No valid k/cluster combinations found.")
        return

    matrices = {}
    for metric in metric_info:
        metric_data = data[data["metric"] == metric]
        if metric_data.empty:
            continue

        means = metric_data.pivot_table(
            index=["clusters", "k"],
            columns="method",
            values="value",
            aggfunc="mean",
        )
        if not {"PCA", "GCN"}.issubset(means.columns):
            continue

        difference = (means["GCN"] - means["PCA"]).unstack("k")
        matrices[metric] = difference.reindex(
            index=all_clusters, columns=all_k
        )

    if not matrices:
        print("No metrics had both PCA and GCN values.")
        return

    # Fixed 2x3 layout; unused panels are hidden if a metric is unavailable.
    fig, axes = plt.subplots(
        2, 3,
        figsize=(24, 14),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = axes.ravel()

    for ax, (metric, (display_name, larger_is_better)) in zip(
        axes, metric_info.items()
    ):
        if metric not in matrices:
            ax.set_visible(False)
            continue

        matrix = matrices[metric]
        values = matrix.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            ax.set_visible(False)
            continue

        # Each metric gets its own symmetric colour scale because units/ranges
        # differ substantially between metrics.
        limit = max(float(np.max(np.abs(finite))), 1e-12)
        image = ax.imshow(
            values,
            aspect="auto",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )

        ax.set_title(display_name, fontsize=18, fontweight="bold", pad=14)
        ax.set_xticks(np.arange(len(all_k)))
        ax.set_xticklabels(all_k, fontsize=14)
        ax.set_yticks(np.arange(len(all_clusters)))
        ax.set_yticklabels(all_clusters, fontsize=14)
        ax.set_xlabel("k (number of neighbours)", fontsize=16, labelpad=10)
        ax.set_ylabel("Number of clusters", fontsize=16, labelpad=10)
        ax.tick_params(axis="both", which="major", labelsize=14, pad=6)

        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                if np.isfinite(value):
                    ax.text(
                        col, row, f"{value:+.3f}",
                        ha="center", va="center", fontsize=12,
                    )

        direction = "higher" if larger_is_better else "lower"
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=12)
        colorbar.ax.set_ylabel(
            "GCN − PCA",
            rotation=90,
            va="bottom",
            fontsize=12,
        )

    fig.suptitle(
        "PCA vs GCN: Difference Heatmaps across Experimental Design",
        fontsize=22,
        fontweight="bold",
    )

    output_path = output_dir / "all_metric_difference_heatmaps.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved combined heatmap figure: {output_path}")
    print(f"Combined difference heatmap saved under: {output_dir}")


def find_experiments(results_dir: Path, output_dir: Path):
    """Find experiment folders, excluding the output folder if nested in results."""
    output_dir = output_dir.resolve()
    return sorted(
        path for path in results_dir.iterdir()
        if path.is_dir() and path.resolve() != output_dir
    )


def main():
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Generate PCA-versus-GCN metric difference heatmaps."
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
        help="Output directory (default: <results-dir>/difference_heatmaps).",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else results_dir / "difference_heatmaps"
    )

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    experiments = find_experiments(results_dir, output_dir)
    if not experiments:
        print(f"No experiment subdirectories found in {results_dir}")
        return

    plot_metric_difference_heatmaps(experiments, output_dir)


if __name__ == "__main__":
    main()
