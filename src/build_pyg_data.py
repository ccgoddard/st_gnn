"""
Convert the processed AnnData object into a PyTorch Geometric Data object.
"""
from pathlib import Path
import argparse
import numpy as np
import scanpy as sc
import torch
from torch_geometric.data import Data

def load_pyg_data(input_path: Path) -> Data:
    """Load expression features and spatial connectivity."""
    adata = sc.read_h5ad(input_path)
    if "spatial_connectivities" not in adata.obsp:
        raise ValueError(
            "No spatial graph found. "
            "Run src/build_graph.py first."
        )

    # Convert expression matrix into NumPy array.
    if hasattr(adata.X, "toarray"):
        X = adata.X.toarray()
    else:
        X = np.asarray(adata.X)
    # Convert expression matrix into PyTorch tensor.
    x = torch.tensor(
        X,
        dtype=torch.float32
    )
    # Convert adjacency matrix into PyG edge_index format.
    adjacency = adata.obsp[
        "spatial_connectivities"
    ].tocoo()

    edge_index = torch.tensor(
        np.vstack(
            (
                adjacency.row,
                adjacency.col
            )
        ),
        dtype=torch.long
    )
    # Assemble PyG Data object.
    data = Data(
        x=x,
        edge_index=edge_index
    )
    return data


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
        "--output",
        type=Path,
        default=Path(
            "data/processed/mouse_brain_graph.pt"
        )
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Could not find input file: {args.input}"
        )

    data = load_pyg_data(args.input)
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    torch.save(
        data,
        args.output
    )

    print(
        f"Saved PyG Data object to: {args.output}"
    )
    print(data)
    print(
        f"Number of nodes: {data.num_nodes}"
    )
    print(
        f"Number of directed edge entries: {data.num_edges}"
    )
    print(
        f"Number of features per node: "
        f"{data.num_node_features}"
    )


if __name__ == "__main__":
    main()