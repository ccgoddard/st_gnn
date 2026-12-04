"""
Preprocessing of Visium data (Normalization, Log transformation, Selection of n highly-variable genes).
Stored in an AnnData object.
"""
from pathlib import Path
import argparse
import scanpy as sc
import pandas as pd

def load_spatial_data(data_dir: Path) -> sc.AnnData:
    """
    Load 10x Genomics Visium gene expression matrix and corresponding spatial coordinates.
    """
    matrix_path = data_dir / "filtered_feature_bc_matrix.h5"
    positions_path = data_dir / "spatial" / "tissue_positions.csv"

    if not matrix_path.exists():
        raise FileNotFoundError(f"Expression matrix not found: {matrix_path}")
    if not positions_path.exists():
        raise FileNotFoundError(f"Spatial positions not found: {positions_path}")

    print("Loading expression matrix")
    adata = sc.read_10x_h5(matrix_path,
                           genome=None,
                           gex_only=True)
    adata.var_names_make_unique()
    print(f"Loaded gene expression matrix: {adata.shape}")

    print("Loading spatial coordinates")
    positions = pd.read_csv(positions_path)

    # Modern 10x datasets contain column headers
    expected_columns = {"barcode",
                        "in_tissue",
                        "array_row",
                        "array_col",
                        "pxl_row_in_fullres",
                        "pxl_col_in_fullres",}

    # While older ones do not
    if not expected_columns.issubset(positions.columns):
        positions = pd.read_csv(
            positions_path,
            header=None,
            names=["barcode",
                   "in_tissue",
                   "array_row",
                   "array_col",
                   "pxl_row_in_fullres",
                   "pxl_col_in_fullres",]
        )

    positions = positions.set_index("barcode")
    # Match coords to exp.matrix barcodes
    positions = positions.reindex(adata.obs_names)

    if positions.isna().any().any():
        raise ValueError(
            "Some expression barcodes could not be matched to spatial coordinates."
        )

    # Only keepy spots in-tissue
    in_tissue = positions["in_tissue"].astype(int).to_numpy() == 1
    adata = adata[in_tissue].copy()
    positions = positions.loc[adata.obs_names]

    # Store spatial coords in AnnData, conventionally x=pixel col, y=pixel row
    adata.obsm["spatial"] = positions[["pxl_col_in_fullres","pxl_row_in_fullres"]].to_numpy()
    adata.obs["array_row"] = positions["array_row"].to_numpy()
    adata.obs["array_col"] = positions["array_col"].to_numpy()

    print(f"Retained tissue spots: {adata.n_obs}")
    return adata

def preprocess(adata: sc.AnnData, n_top_genes: int=3000) -> sc.AnnData:
    """
    Normalize, log-transform, and select highly-variable genes (default 3000 HVGs)
    """
    # Preserve raw counts
    adata.layers["counts"] = adata.X.copy()
    print("Normalizing gene expression")
    sc.pp.normalize_total(adata, target_sum=1e4)
    print("Applying log transformation")
    sc.pp.log1p(adata)
    print(f"Selecting top {n_top_genes} highly-variable genes")
    sc.pp.highly_variable_genes(adata,
                                n_top_genes=n_top_genes,
                                flavor="seurat")
    adata = adata[:,adata.var["highly_variable"]].copy()

    print(f"Processed expression matrix: {adata.shape}")
    return adata

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess 10x Genomics spatial transcriptomics data."
    )
    parser.add_argument("--data-dir",
                        type=Path,
                        default=("data/raw/mousebrain"),
                        help="Directory containing the 10x dataset.")
    parser.add_argument("--output",
                        type=Path,
                        default=("data/processed/mouse_brain_processed.h5ad"),
                        help="Output AnnData file.")
    parser.add_argument("--n-top-genes",
                        type=int,
                        default=3000,
                        help="Number of highly-variable genes to retain.")
    args = parser.parse_args()
    adata = load_spatial_data(args.data_dir)
    adata = preprocess(adata, args.n_top_genes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving processed data to {args.output}")
    adata.write_h5ad(args.output)
    print("Preprocessing complete!")

if __name__ == "__main__":
    main()