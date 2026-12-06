"""
Evaluate spatial coherence of PCA and GCN cluster assignments.
Using these metrics:
    1. Fraction of Neighbours in the Same Cluster (FNSC)
    2. Moran's I (calc separately for each cluster)
"""
# Using three existing files from the workflow:
#   1. 'mouse_brain_processed.h5ad'     - KNN graph
#   2. 'mouse_brain_pca_baseline.h5ad'  - PCA cluster assignments
#   3. 'mouse_brain_gcn.h5ad'           - GCN cluster assignments

from pathlib import Path
import argparse
import json
import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix

def load_spatial_graph(input_path):
    """Load spatial adjacency matrix and spot identifiers."""
    adata = sc.read_h5ad(input_path)

    if "spatial_connectivities" not in adata.obsp:
        raise ValueError(
            "Spatial graph not found in AnnData object."
            "Run build_graph.py first."
        )

    adjacency = adata.obsp["spatial_connectivities"].tocsr()
    return adjacency, adata.obs_names

def load_cluster_labels(input_path, label_column, spot_names):
    """Load cluster labels and align them to graph spot order."""
    adata = sc.read_h5ad(input_path)

    if label_column not in adata.obs.columns:
        raise ValueError(
            f"Cluster column '{label_column} "
            f"not found in {input_path}."
        )

    # Confirm every spot has corresponding label.
    missing = spot_names.difference(adata.obs_names)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} graph spots are missing "
            f"from {input_path}."
        )

    # Align labels to graph's order of obs's.
    labels = adata.obs.loc[spot_names, label_column].to_numpy()
    return labels

def calc_fnsc(adjacency, labels):
    """
    Calculate Fraction of Neighbours in the Same Cluster.
    
    For each spot: FNSC = same-cluster neighbours / total neighbours

    Final score: average across all spots.
    """
    adjacency = adjacency.tocsr()
    n_spots = len(labels)

    if adjacency.shape != (n_spots, n_spots):
        raise ValueError(
            "Adjacency matrix dimensions do not match the number of cluster labels."
        )

    # Identify same-cluster neighbours.
    same_cluster = (labels[:,None] == labels[None,:]).astype(np.float64)
    # Count same-cluster neighbours for each spot.
    same_cluster_counts = np.asarray(adjacency.multiply(same_cluster).sum(axis=1)).flatten()
    # Count all neighbours for each spot.
    neighbour_counts = np.asarray(adjacency.sum(axis=1)).flatten()
    if np.any(neighbour_counts==0):
        raise ValueError("At least one spot has no spatial neighbours.")

    # Calculate proportion for each spot.
    spot_fnsc = (same_cluster_counts / neighbour_counts)
    return float(np.mean(spot_fnsc))

def calc_morans_i(adjacency, values):
    """
    Calculate global Moran's I.

    Formula: I = (N/S0) * [sum_i sum_j w_ij (x_i-mean_x)(x_j-mean_x)] / [sum_i (x_i-mean_x)^2]
    Where:
        N   =   number of spots
        S0  =   sum of all adjacency weights
        w   =   spatial adjacency matrix
        x   =   binary cluster membership indicator
    """
    adjacency = adjacency.tocsr()
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean_value = np.mean(values)
    deviations = values - mean_value
    denominator = np.sum(deviations**2)
    
    if denominator == 0:
        raise ValueError(
            "Moran's I is undefined for a constant variable."
            )

    # Sum of all spatial weights (S0).
    s0 = float(adjacency.sum())
    # Spatially weighted cross-products (Note: @ is for matrix mult).
    numerator = float(deviations @ (adjacency @ deviations))
    
    morans_i = (n/s0) * (numerator/denominator)
    return float(morans_i)

def eval_spatial_coherence(adjacency, labels):
    """Calculate FNSC and categorical Moran's I."""
    unique_clusters, cluster_counts = np.unique(labels, return_counts=True)

    # Calc FNSC
    fnsc = calc_fnsc(adjacency, labels)

    # Calc Moran's I separately for each cluster.
    cluster_morans = {}
    for cluster in unique_clusters:
        # Binary indicator for cluster membership.
        indicator = (labels==cluster).astype(np.float64)
        morans_i = calc_morans_i(adjacency, indicator)
        cluster_morans[str(cluster)] = morans_i

    # Average across clusters
    mean_morans_i = float(np.mean(list(cluster_morans.values())))
    # Record cluster sizes.
    cluster_sizes = {
        str(cluster): int(count) for cluster, count in zip(unique_clusters, cluster_counts)
    }

    results = {
        "fnsc": fnsc,
        "mean_morans_i": mean_morans_i,
        "cluster_morans_i": cluster_morans,
        "cluster_sizes": cluster_sizes
    }
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-input",
                        type=Path,
                        default=Path("data/processed/mouse_brain_processed.h5ad"))
    parser.add_argument("--pca-input",
                        type=Path,
                        default=Path("data/processed/mouse_brain_pca_baseline.h5ad"))
    parser.add_argument("--gcn-input",
                        type=Path,
                        default=Path("data/processed/mouse_brain_gcn.h5ad"))
    parser.add_argument("--output",
                        type=Path,
                        default=Path("results/spatial_metrics.json"))
    args = parser.parse_args()

    # Make sure input files exist.
    for path in (args.graph_input, args.pca_input, args.gcn_input):
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find input file: {path}"
            )

    # Load graph.
    adjacency, spot_names = load_spatial_graph(args.graph_input)
    print("Loaded spatial graph:")
    print(f"Spots: {adjacency.shape[0]}")
    print(f"Directed edge entries: {adjacency.nnz}")

    # Load and align cluster labels.
    pca_labels = load_cluster_labels(args.pca_input, "pca_kmeans", spot_names)
    gcn_labels = load_cluster_labels(args.gcn_input, "gcn_kmeans", spot_names)

    # Evaluate.
    print("\nEvaluating PCA clustering.")
    pca_results = eval_spatial_coherence(adjacency, pca_labels)
    print("Evaluating GCN clustering.")
    gcn_results = eval_spatial_coherence(adjacency, gcn_labels)
    # Combine results.
    results = {
        "PCA": pca_results,
        "GCN": gcn_results
    }
    # Save results.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=4)

    # Print comparison in console.
    print("\nSpatial Coherence Comparison")
    print("-" * 55)
    print(
        f"{'Metric':<25}"
        f"{'PCA':>12}"
        f"{'GCN':>12}"
    )
    print("-" * 55)
    print(
        f"{'FNSC':<25}"
        f"{pca_results['fnsc']:>12.4f}"
        f"{gcn_results['fnsc']:>12.4f}"
    )
    print(
        f"{'Mean Moran\'s I':<25}"
        f"{pca_results['mean_morans_i']:>12.4f}"
        f"{gcn_results['mean_morans_i']:>12.4f}"
    )
    print("-" * 55)
    print("\nPCA cluster-specific Moran's I:")
    for cluster, value in (pca_results["cluster_morans_i"].items()):
        print(f"Cluster {cluster}: {value:.4f}")
    print("\nGCN cluster-specific Moran's I:")
    for cluster, value in (gcn_results["cluster_morans_i"].items()):
        print(f"Cluster {cluster}: {value:.4f}")
    print(f"\nSaved results to: {args.output}")

if __name__ == "__main__":
    main()