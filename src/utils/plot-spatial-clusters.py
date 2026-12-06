#!/usr/bin/env python3
"""
Plot spatial cluster assignments from PCA and GCN AnnData (.h5ad) files
alongside SPIRAL reference regions.

The GCN file is assumed to have the same general AnnData layout as the PCA
file. Cluster columns are detected from common names; override them with
--pca-key and --gcn-key if necessary.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def decode_strings(values):
    """Convert HDF5 byte/string arrays to ordinary Python strings."""
    return [
        x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
        for x in values
    ]

def read_h5ad_obs_column(path: Path, requested_key: str | None, candidates: list[str]):
    """Read spot IDs and one obs column, including AnnData categorical columns."""
    with h5py.File(path, "r") as f:
        if "obs" not in f or "_index" not in f["obs"]:
            raise ValueError(f"{path} does not contain the expected AnnData obs/_index.")

        obs = f["obs"]
        index_node = obs["_index"]
        if isinstance(index_node, h5py.Group):
            spot_ids = decode_strings(index_node["values"][:])
        else:
            spot_ids = decode_strings(index_node[:])

        key = requested_key
        if key is None:
            key = next((name for name in candidates if name in obs), None)
        if key is None or key not in obs:
            available = list(obs.keys())
            raise KeyError(
                f"Could not find a cluster column in {path}. "
                f"Tried {candidates}; available obs columns: {available}. "
                "Specify the correct column with the relevant --*-key option."
            )

        node = obs[key]
        if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
            categories = decode_strings(node["categories"][:])
            codes = node["codes"][:]
            labels = [
                categories[int(code)] if int(code) >= 0 else "Missing"
                for code in codes
            ]
        elif isinstance(node, h5py.Dataset):
            raw = node[:]
            labels = decode_strings(raw) if raw.dtype.kind in ("S", "O", "U") else [str(x) for x in raw]
        else:
            raise ValueError(f"Unsupported HDF5 representation for obs/{key} in {path}.")

    if len(spot_ids) != len(labels):
        raise ValueError(f"Spot ID and cluster-label counts differ in {path}.")
    return pd.DataFrame({"spot_id": spot_ids, "cluster": labels}), key

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pca", required=True, type=Path, help="PCA AnnData .h5ad file")
    parser.add_argument("--gcn", required=True, type=Path, help="GCN AnnData .h5ad file")
    parser.add_argument("--coords", required=True, type=Path, help="SPIRAL coordinate CSV")
    parser.add_argument("--metadata", required=True, type=Path, help="SPIRAL metadata CSV")
    parser.add_argument("--pca-key", default=None, help="PCA cluster column in .obs (auto-detected by default)")
    parser.add_argument("--gcn-key", default=None, help="GCN cluster column in .obs (auto-detected by default)")
    parser.add_argument("--output", type=Path, default=Path("results/spatial_cluster_comparison.png"))
    parser.add_argument("--title", default="Spatial clustering comparison: PCA, GCN, and SPIRAL reference")
    parser.add_argument("--point-size", type=float, default=13.0)
    args = parser.parse_args()

    for p in (args.pca, args.gcn, args.coords, args.metadata):
        if not p.is_file():
            parser.error(f"Input file does not exist: {p}")

    # The uploaded SPIRAL coordinate CSV has columns x and y and DAPI-prefixed
    # spot IDs. Strip that prefix so they match the AnnData barcodes.
    coords = pd.read_csv(args.coords, index_col=0)
    if not {"x", "y"}.issubset(coords.columns):
        parser.error(f"Coordinate file must contain x and y columns; found {list(coords.columns)}")
    coords.index = coords.index.astype(str).str.replace(r"^DAPI-", "", regex=True)
    coords = coords[["x", "y"]].copy()
    coords.index.name = "spot_id"

    pca_df, pca_key = read_h5ad_obs_column(
        args.pca, args.pca_key, ["pca_kmeans", "kmeans", "clusters", "cluster"]
    )
    gcn_df, gcn_key = read_h5ad_obs_column(
        args.gcn, args.gcn_key, ["gcn_kmeans", "gcn_clusters", "kmeans", "clusters", "cluster", "pca_kmeans"]
    )
    
    metadata = pd.read_csv(args.metadata, index_col=0)
    celltype_new = metadata["celltype_new"]
    region = metadata["region"]
    metadata.index = (metadata.index.astype(str).str.replace(r"^DAPI-","",regex=True))

    # Join by barcode rather than relying on row ordering across files.
    data = coords.join(pca_df.set_index("spot_id"), how="inner")
    data = data.rename(columns={"cluster": "pca_cluster"})
    data = data.join(gcn_df.set_index("spot_id").rename(columns={"cluster": "gcn_cluster"}), how="inner")
    data = data.join(metadata[["region", "celltype_new"]], how="inner")
    data = data.dropna(subset=["x", "y", "pca_cluster", "gcn_cluster", "region", "celltype_new"])

    if data.empty:
        parser.error("No matching spots across the PCA, GCN, coordinate, and metadata files.")
    if data.index.has_duplicates:
        parser.error("Duplicate spot IDs found after joining inputs.")

    # Use the same spatial coordinate system and orientation in all panels.
    # SPIRAL coordinates are image-like coordinates, so invert y for display.
    panels = [
        ("PCA clusters", "pca_cluster"),
        ("GCN clusters", "gcn_cluster"),
        (f"SPIRAL regions", "region"),
        (f"SPIRAL cell types", "celltype_new")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14), constrained_layout=True)
    for ax, (panel_title, column) in zip(axes.flat, panels):
        labels = data[column].astype(str)
        categories = sorted(labels.unique(), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
        codes = pd.Categorical(labels, categories=categories).codes
        scatter = ax.scatter(
            data["x"], data["y"], c=codes, cmap="tab20",
            s=args.point_size, marker="s", linewidths=0
        )
        ax.set_title(panel_title, fontsize=15, pad=12)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        handles = []
        cmap = plt.get_cmap("tab20", max(len(categories), 1))
        from matplotlib.lines import Line2D
        for i, label in enumerate(categories):
            handles.append(Line2D(
                [0], [0], marker="s", linestyle="",
                markerfacecolor=cmap(i), markeredgecolor="none",
                markersize=7, label=str(label)
            ))
        ax.legend(handles=handles, title="Cluster / region", loc="best",
                  fontsize=8, title_fontsize=9, frameon=True)

    fig.suptitle(
        f"{args.title}\n{len(data):,} matched spots | PCA: {pca_key} | GCN: {gcn_key}",
        fontsize=17
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {args.output}")
    print(f"Matched spots: {len(data):,}")
    print(f"PCA cluster column: {pca_key}")
    print(f"GCN cluster column: {gcn_key}")
    print(f"PCA clusters: {data['pca_cluster'].nunique()}")
    print(f"GCN clusters: {data['gcn_cluster'].nunique()}")


if __name__ == "__main__":
    main()
