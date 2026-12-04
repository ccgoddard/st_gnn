from pathlib import Path
import argparse
import json
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.colors import ListedColormap

def get_hires_scale_factor(json_path):
    """Read tissue_hires_scalef from the 10x scalefactors JSON."""
    with open(json_path, "r") as file:
        scalefactors = json.load(file)

    scale = float(scalefactors["tissue_hires_scalef"])

    print(f"Using high-resolution scale factor: {scale}")
    return scale

def load_cluster_labels(baseline, result_path, cluster_column):
    """Load cluster labels and align them to the baseline spot IDs."""
    result = ad.read_h5ad(result_path)

    if cluster_column not in result.obs.columns:
        raise ValueError(
            f"Column '{cluster_column}' not found in {result_path}. "
            f"Available columns: {list(result.obs.columns)}"
        )

    # Align cluster labels to the baseline AnnData spot order.
    labels = result.obs[cluster_column].reindex(baseline.obs_names)

    if labels.isna().any():
        missing = labels.isna().sum()
        raise ValueError(
            f"{missing} spots could not be matched between "
            "the baseline and clustering results."
        )
    return labels.astype(str)

def draw_cluster_overlay(
    image,
    spatial_coordinates,
    labels,
    scale_factor,
    output_path,
    title
):
    """Overlay cluster assignments on the original tissue image."""
    categories = sorted(labels.unique())

    # Generate a discrete colour map.
    cmap = plt.get_cmap("tab10", len(categories))
    colors = cmap(np.arange(len(categories)))

    fig, ax = plt.subplots(figsize=(12, 12))

    # Display the original, unmodified tissue image.
    ax.imshow(image)

    # Convert full-resolution coordinates to hires image coordinates.
    x = spatial_coordinates[:, 0] * scale_factor
    y = spatial_coordinates[:, 1] * scale_factor

    # Plot each cluster.
    for index, category in enumerate(categories):
        mask = labels.to_numpy() == category

        ax.scatter(
            x[mask],
            y[mask],
            s=13,
            color=colors[index],
            label=f"Cluster {category} (n={mask.sum()})",
            alpha=0.85,
            edgecolors="black",
            linewidths=0.15
        )

    ax.set_title(title, fontsize=15)
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=9,
        frameon=True,
        title="K-means clusters"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Overlay PCA and GCN clusters on the original Visium tissue image.")
    parser.add_argument(
        "--baseline",
        default="data/processed/mouse_brain_processed.h5ad",
        help="Processed AnnData file containing spatial coordinates."
    )
    parser.add_argument(
        "--pca",
        default="data/processed/mouse_brain_pca_baseline.h5ad",
        help="PCA clustering results."
    )
    parser.add_argument(
        "--gcn",
        default="data/processed/mouse_brain_gcn.h5ad",
        help="GCN clustering results."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to tissue_hires_image.png."
    )
    parser.add_argument(
        "--scalefactors",
        required=True,
        help="Path to scalefactors_json.json."
    )
    parser.add_argument(
        "--output-dir",
        default="results/cluster_overlays",
        help="Directory for output figures."
    )
    args = parser.parse_args()

    # Load baseline spatial data.
    baseline = ad.read_h5ad(args.baseline)

    if "spatial" not in baseline.obsm:
        raise ValueError("Baseline AnnData does not contain spatial coordinates.")

    spatial_coordinates = np.asarray(baseline.obsm["spatial"])

    # Load image and scale factor.
    image = Image.open(args.image).convert("RGB")
    scale_factor = get_hires_scale_factor(args.scalefactors)

    print(f"Loaded tissue image: {image.width} x {image.height}")
    print(f"Loaded {baseline.n_obs} spatial spots.")

    # Load and align PCA and GCN cluster labels.
    pca_labels = load_cluster_labels(
        baseline,
        args.pca,
        "pca_kmeans"
    )

    gcn_labels = load_cluster_labels(
        baseline,
        args.gcn,
        "gcn_kmeans"
    )

    # Create output directory.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate PCA overlay.
    draw_cluster_overlay(
        image=image,
        spatial_coordinates=spatial_coordinates,
        labels=pca_labels,
        scale_factor=scale_factor,
        output_path=output_dir / "pca_overlay.png",
        title="PCA + K-means Spatial Clusters"
    )

    # Generate GCN overlay.
    draw_cluster_overlay(
        image=image,
        spatial_coordinates=spatial_coordinates,
        labels=gcn_labels,
        scale_factor=scale_factor,
        output_path=output_dir / "gcn_overlay.png",
        title="GCN + K-means Spatial Clusters"
    )
    print("\nCluster overlays completed.")

if __name__ == "__main__":
    main()