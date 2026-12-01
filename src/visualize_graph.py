"""
Overlay the stored spatial graph on the Visium tissue image.
"""
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import scanpy as sc
from scipy.sparse import triu
from matplotlib.collections import LineCollection


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/processed/mouse_brain_processed.h5ad"
        )
    )
    parser.add_argument(
        "--spatial-dir",
        type=Path,
        default=Path(
            "data/raw/mousebrain/spatial"
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/spatial_graph.png"
        )
    )
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input)
    if "spatial_connectivities" not in adata.obsp:
        raise ValueError(
            "No spatial graph found. "
            "Run src/build_graph.py first."
        )
    image_path = (
        args.spatial_dir /
        "tissue_hires_image.png"
    )
    scalefactors_path = (
        args.spatial_dir /
        "scalefactors_json.json"
    )

    # Load tissue image.
    img = mpimg.imread(image_path)

    # Load image scaling factors.
    with open(
        scalefactors_path,
        "r",
        encoding="utf-8"
    ) as handle:

        scalefactors = json.load(handle)

    # Retrieve spatial coordinates.
    spatial = np.asarray(
        adata.obsm["spatial"]
    )

    # Scale coordinates to match high-resolution image.
    spatial_hires = (
        spatial *
        scalefactors["tissue_hires_scalef"]
    )
    adjacency = adata.obsp[
        "spatial_connectivities"
    ].tocsr()

    # Extract upper triangle so each undirected
    # connection is plotted only once.
    upper_adjacency = triu(
        adjacency,
        k=1
    ).tocoo()
    edge_pairs = np.column_stack(
        (
            upper_adjacency.row,
            upper_adjacency.col
        )
    )
    lines = spatial_hires[edge_pairs]

    # Generate visualization.
    fig, ax = plt.subplots(
        figsize=(10, 10)
    )
    ax.imshow(img)
    connections = LineCollection(
        lines,
        colors="cyan",
        linewidths=0.3,
        alpha=0.25
    )
    ax.add_collection(connections)

    # Plot individual spots.
    ax.scatter(
        spatial_hires[:, 0],
        spatial_hires[:, 1],
        s=4,
        color="red"
    )
    k = adata.uns.get(
        "spatial_graph_k",
        "unknown"
    )
    ax.set_title(
        f"KNN Spatial Graph (k={k})"
    )
    ax.axis("off")

    # Save visualization.
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    fig.savefig(
        args.output,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(
        f"Saved graph visualization to: {args.output}"
    )
    print(f"Spots: {adata.n_obs}")
    print(
        f"Undirected connections: {len(edge_pairs)}"
    )


if __name__ == "__main__":
    main()