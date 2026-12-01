"""
Establish a baseline PCA + K-means clustering baseline for spatial transcriptomics.

Accepts args for number of clusters:
    python ./baseline_pca.py --n-clusters 8

Also other optional args:
    --n-components 50
    --n-cluster 8
    --seed 42
"""
from pathlib import Path
import argparse
import json
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

def run_pca(adata, n_components=50, seed=42):
    """Run PCA on gene expression matrix."""
    # Convert sparse expression matrix to NumPy array.
    if hasattr(adata.X, "toarray"):
        X = adata.X.toarray()
    else:
        X = np.asarray(adata.X)

    # Perform PCA
    pca = PCA(n_components=n_components,
              random_state=seed)
    X_pca = pca.fit_transform(X)

    # Store PCA info in AnnData object
    adata.obsm["X_pca"] = X_pca
    adata.uns["pca_explained_variance_ratio"] = (pca.explained_variance_ratio_)
    return adata, X_pca, pca

def cluster_pca(X_pca, n_clusters=8, seed=42):
    """Apply K-means clustering to PCA results."""
    kmeans = KMeans(n_clusters=n_clusters,
                    n_init=20,
                    random_state=seed)
    labels = kmeans.fit_predict(X_pca)
    return labels, kmeans

def evaluate_clustering(X_pca, labels):
    """Calculate clustering separation metrics."""
    n_clusters = len(np.unique(labels))
    if n_clusters < 2 or n_clusters >= len(labels):
        raise ValueError(
            "Clustering evaluation requires between 2 and n_samples-1 clusters."
        )
    metrics = {
        "silhouette_score": float(silhouette_score(X_pca,labels)),
        "davies_bouldin_score": float(davies_bouldin_score(X_pca,labels)),
        "calinski_harabasz_score": float(calinski_harabasz_score(X_pca,labels))
    }
    return metrics

def plot_clusters(adata, labels, output_path):
    """Visualization of PCA clusters in spatial coordinates."""
    spatial = np.asarray(adata.obsm["spatial"])
    fig, ax = plt.subplots(figsize=(9,9))
    scatter = ax.scatter(
        spatial[:,0],
        spatial[:,1],
        c=labels,
        cmap="tab20",
        s=8
    )
    ax.set_title("PCA + K-means Spatial Clusters")
    ax.set_xlabel("Pixel column")
    ax.set_ylabel("Pixel row")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    legend = ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="best"
    )
    ax.add_artist(legend)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",
                        type=Path,
                        default=Path("data/processed/mouse_brain_processed.h5ad"))
    parser.add_argument("--output",
                        type=Path,
                        default=Path("data/processed/mouse_brain_pca_baseline.h5ad"))
    parser.add_argument("--results-dir",
                        type=Path,
                        default=Path("results"))
    parser.add_argument("--n-components",
                        type=int,
                        default=50)
    parser.add_argument("--n-clusters",
                        type=int,
                        required=True)
    parser.add_argument("--seed",
                        type=int,
                        default=42)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Could not find input file: {args.input}")

    # Load processed AnnData object.
    adata = sc.read_h5ad(args.input)
    print("Loaded AnnData:")
    print(adata)

    # Perform PCA.
    adata, X_pca, pca = run_pca(
        adata,
        n_components=args.n_components,
        seed=args.seed
    )
    # Perform K-means clustering.
    labels, kmeans = cluster_pca(
        X_pca,
        n_clusters=args.n_clusters,
        seed=args.seed
    )
    # Store cluster assignments.
    adata.obs["pca_kmeans"] = labels.astype(str)

    # Evaluate clustering.
    metrics = evaluate_clustering(X_pca, labels)

    # Record analysis parameters.
    adata.uns["pca_baseline_parameters"] = {
        "n_components": args.n_components,
        "n_clusters": args.n_clusters,
        "seed": args.seed
    }

    # Save results.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.output)

    # Save evaluation metrics.
    metrics_path = Path(args.results_dir / "pca_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)

    # Generate spatial cluster visualization.
    plot_clusters(
        adata,
        labels,
        Path(args.results_dir / "pca_clusters.png")
    )
    
    # Print summary.
    print("\nPCA explained variance:")
    print(f"{pca.explained_variance_ratio_.sum():.4f}")
    print("\nClustering metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nCluster sizes:")
    unique, counts = np.unique(
        labels,
        return_counts=True
    )
    for cluster, count in zip(unique, counts):
        print(f"Cluster {cluster}: {count} spots")

    print(f"\nSaved AnnData results to: {args.output}")
    print(f"Saved metrics to: {metrics_path}")
    print("Saved cluster visualization to: results/pca_clusters.png")


if __name__ == "__main__":
    main()