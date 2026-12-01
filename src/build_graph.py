"""
Build a spatial KNN graph and store it in an AnnData object.

Accepts args for values of k for K-NN:
    python ./build_graph.py --k 6
"""
from pathlib import Path
import argparse
import numpy as np
import scanpy as sc
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


def build_spatial_graph(adata, k: int = 6):
    """Build a symmetrized Euclidean k-nearest-neighbour graph."""
    if "spatial" not in adata.obsm:
        raise ValueError(
            "AnnData object does not contain adata.obsm['spatial']."
        )

    coordinates = np.asarray(adata.obsm["spatial"])
    n_spots = adata.n_obs

    if k < 1 or k >= n_spots:
        raise ValueError(
            f"k must be between 1 and {n_spots - 1}."
        )

    tree = cKDTree(coordinates)

    #  k + 1 because the closest result is the spot itself.
    distances, indices = tree.query(coordinates, k=k + 1)

    # Remove self-connections.
    neighbor_indices = indices[:, 1:]

    # Construct directed edges.
    source = np.repeat(np.arange(n_spots), k)
    target = neighbor_indices.reshape(-1)
    directed_edges = np.column_stack((source, target))

    # Add reverse connections.
    reverse_edges = directed_edges[:, ::-1]
    undirected_edges = np.vstack(
        (directed_edges, reverse_edges)
    )
    # Remove duplicate connections.
    undirected_edges = np.unique(
        undirected_edges,
        axis=0
    )

    # Construct sparse adjacency matrix.
    adjacency = csr_matrix(
        (
            np.ones(
                undirected_edges.shape[0],
                dtype=np.float32
            ),
            (
                undirected_edges[:, 0],
                undirected_edges[:, 1]
            )
        ),
        shape=(n_spots, n_spots)
    )

    # Store graph in AnnData.
    adata.obsp["spatial_connectivities"] = adjacency
    adata.uns["spatial_graph_k"] = int(k)
    return adata


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/processed/mouse_brain_processed.h5ad"
        ),
        help="Input processed AnnData file."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/mouse_brain_processed.h5ad"
        ),
        help="Output AnnData file."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=6,
        help="Number of neighbours per spot."
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Could not find input file: {args.input}"
        )

    adata = sc.read_h5ad(args.input)
    adata = build_spatial_graph(
        adata,
        k=args.k
    )
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    adata.write_h5ad(args.output)
    adjacency = adata.obsp[
        "spatial_connectivities"
    ]
    print(f"Saved AnnData object to: {args.output}")
    print(f"Nodes: {adata.n_obs}")
    print(f"Directed edge entries: {adjacency.nnz}")
    print(f"K: {args.k}")


if __name__ == "__main__":
    main()