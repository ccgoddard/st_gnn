from pathlib import Path
import argparse
import json
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import Circle, Patch

def get_spatial_scale_factors(json_path):
    """Read the hires scale factor and Visium spot diameter from 10x JSON."""
    with open(json_path, "r") as file:
        scalefactors = json.load(file)

    required = {"tissue_hires_scalef", "spot_diameter_fullres"}
    missing = required.difference(scalefactors)
    if missing:
        raise ValueError(
            f"{json_path} is missing required entries: {sorted(missing)}"
        )

    hires_scale = float(scalefactors["tissue_hires_scalef"])
    spot_diameter_fullres = float(scalefactors["spot_diameter_fullres"])
    spot_diameter_hires = spot_diameter_fullres * hires_scale

    print(f"Using high-resolution scale factor: {hires_scale}")
    print(f"Spot diameter at hires resolution: {spot_diameter_hires:.2f} pixels")
    return hires_scale, spot_diameter_hires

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
    spot_diameter_hires,
    output_path,
    title,
    spot_scale=1.0
):
    """Overlay cluster assignments on the original tissue image."""
    categories = sorted(labels.unique())
    cmap = plt.get_cmap("tab10", len(categories))
    colors = cmap(np.arange(len(categories)))
    color_by_category = dict(zip(categories, colors))

    x = np.asarray(spatial_coordinates[:,0], dtype=float) * scale_factor
    y = np.asarray(spatial_coordinates[:,1], dtype=float) * scale_factor

    if len(x) != len(labels):
        raise ValueError(
            f"Coordinate count ({len(x)}) does not match label counts ({len(labels)})."
        )

    radius = (spot_diameter_hires * spot_scale) / 2.0
    label_values = labels.to_numpy()

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(image)

    # Plot each cluster.
    for index, category in enumerate(categories):
        mask = labels.to_numpy() == category
        for spot_x, spot_y in zip(x[mask], y[mask]):
            ax.add_patch(
                Circle(
                    (spot_x, spot_y),
                    radius=radius,
                    facecolor=color_by_category[category],
                    edgecolor="none",
                    alpha=0.95
                )
            )

    legend_handles = [
        Patch(
            facecolor=color_by_category[category],
            edgecolor="none",
            label=f"Cluster {category} (n={(label_values==category).sum()})"
        )
        for category in categories
    ]

    ax.set_title(title, fontsize=15)
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(
        handles=legend_handles,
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
    parser.add_argument(
        "--spot-scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to the Visium spot diameter. 1.0 uses the "
            "nominal diameter; a slightly larger value can close small gaps."
        ),
    )
    args = parser.parse_args()
    if args.spot_scale <= 0:
        parser.error("--spot-scale must be greater than zero.")

    # Load baseline spatial data.
    baseline = ad.read_h5ad(args.baseline)
    if "spatial" not in baseline.obsm:
        raise ValueError("Baseline AnnData does not contain spatial coordinates.")

    spatial_coordinates = np.asarray(baseline.obsm["spatial"])
    if spatial_coordinates.ndim != 2 or spatial_coordinates.shape[1] != 2:
        raise ValueError(
            "Expected baseline.obsm['spatial'] to have shape (n_spots, 2)."
        )

    # Load image and scale factor.
    image = Image.open(args.image).convert("RGB")
    scale_factor, spot_diameter_hires = get_spatial_scale_factors(args.scalefactors)
    print(f"Loaded tissue image: {image.width} x {image.height}")
    print(f"Loaded {baseline.n_obs} spatial spots.")

    # Load and align PCA and GCN cluster labels.
    pca_labels = load_cluster_labels(baseline, args.pca, "pca_kmeans")
    gcn_labels = load_cluster_labels(baseline, args.gcn, "gcn_kmeans")

    x = spatial_coordinates[:,0] * scale_factor
    y = spatial_coordinates[:,1] * scale_factor
    outside = (
        (x<0) | (x>=image.width)    |
        (y<0) | (y>=image.height)
    )
    if outside.any():
        print(
            f"WARNING: {int(outside.sum())} spot centres fall outside the tissue image boundaries."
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
        spot_diameter_hires=spot_diameter_hires,
        output_path=output_dir / "pca_overlay.png",
        title="PCA + K-means Spatial Clusters",
        spot_scale=args.spot_scale
    )
    # Generate GCN overlay.
    draw_cluster_overlay(
        image=image,
        spatial_coordinates=spatial_coordinates,
        labels=gcn_labels,
        scale_factor=scale_factor,
        spot_diameter_hires=spot_diameter_hires,
        output_path=output_dir / "gcn_overlay.png",
        title="GCN + K-means Spatial Clusters",
        spot_scale=args.spot_scale
    )
    print("\nCluster overlays completed.")

if __name__ == "__main__":
    main()