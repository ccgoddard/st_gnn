from pathlib import Path
import argparse
import json
import anndata as ad
import pandas as pd
from sklearn.metrics import adjusted_rand_score

def load_reference_labels(metadata_path):
    """Load SPIRAL annotations, using the first CSV column as spot IDs."""
    metadata = pd.read_csv(metadata_path, index_col=0)
    # Reference file has 'DAPI-' prefix behind every annotation which we need to remove.
    metadata.index = metadata.index.str.replace(r"^DAPI-", "", regex=True)
    required = {"region", "celltype_new"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(
            f"SPIRAL metadata is missing columns: {sorted(missing)}. "
            f"Available columns: {list(metadata.columns)}"
        )
    if not metadata.index.is_unique:
        raise ValueError("SPIRAL metadata contains duplicate spot IDs.")
    return metadata[["region", "celltype_new"]]

def load_cluster_labels(path, column):
    """Load cluster labels and index them by spot barcode."""
    adata = ad.read_h5ad(path)
    if column not in adata.obs.columns:
        raise ValueError(
            f"Column '{column}' not found in {path}. "
            f"Available columns: {list(adata.obs.columns)}"
        )
    if not adata.obs_names.is_unique:
        raise ValueError(f"{path} contains duplicate observation/spot IDs.")
    return adata.obs[column].copy()

def calc_ari(reference, predicted, reference_name, method_name):
    """Calcualte ARI after aligning labels by spot ID."""
    common_spots = reference.index.intersection(predicted.index)
    if len(common_spots)==0:
        raise ValueError(
            f"No matching spot IDs between SPIRAL annotations and {method_name}."
        )

    reference_aligned = reference.loc[common_spots]
    predicted_aligned = predicted.loc[common_spots]
    # Drop spots missing either reference or predicted labels.
    valid = (
        reference_aligned.notna() &
        predicted_aligned.notna() &
        (reference_aligned.astype(str)!="") &
        (predicted_aligned.astype(str)!="")
    )
    reference_aligned = reference_aligned[valid].astype(str)
    predicted_aligned = predicted_aligned[valid].astype(str)
    if len(reference_aligned) == 0:
        raise ValueError(
            f"No valid paired labels for {reference_name} vs {method_name}."
        )

    score = adjusted_rand_score(reference_aligned, predicted_aligned)
    return {
        "reference_annotation": reference_name,
        "clustering_method": method_name,
        "ari": float(score),
        "n_spots_evaluated": int(len(reference_aligned)),
        "n_reference_categories": int(reference_aligned.nunique()),
        "n_predicted_clusters": int(predicted_aligned.nunique()),
        "n_common_spot_ids": int(len(common_spots)),
        "n_excluded_missing_labels": int(len(common_spots)) - len(reference_aligned)
    }

def main():
    parser = argparse.ArgumentParser(description=(
        "Compare PCA and GCN clusters with SPIRAL DAPI "
        "reference annotations using the Adjusted Rand Index."
        )
    )
    parser.add_argument(
        "--metadata",
        default="data/supplemental/10X_DAPI_meta.csv",
        help="SPIRAL DAPI spot-level metadata CSV.",
    )
    parser.add_argument(
        "--pca",
        default="data/processed/mouse_brain_pca_baseline.h5ad",
        help="AnnData file containing pca_kmeans labels.",
    )
    parser.add_argument(
        "--gcn",
        default="data/processed/mouse_brain_gcn.h5ad",
        help="AnnData file containing gcn_kmeans labels.",
    )
    parser.add_argument(
        "--output",
        default="results/ari_metrics.json",
        help="Output JSON file for ARI results.",
    )
    args = parser.parse_args()

    reference = load_reference_labels(args.metadata)
    pca_labels = load_cluster_labels(args.pca, "pca_kmeans")
    gcn_labels = load_cluster_labels(args.gcn, "gcn_kmeans")
    print(f"SPIRAL metadata spots: {len(reference)}")
    print(f"PCA result spots: {len(pca_labels)}")
    print(f"GCN result spots: {len(gcn_labels)}")

    results = []
    for annotation in ("region", "celltype_new"):
        results.append(
            calc_ari(
                reference[annotation],
                pca_labels,
                annotation,
                "PCA + K-means",
            )
        )
        results.append(
            calc_ari(
                reference[annotation],
                gcn_labels,
                annotation,
                "GCN + K-means",
            )
        )

    # Report coverage explicitly. Different overlap counts can indicate
    # missing spots or inconsistent barcode formats.
    output = {
        "description": (
            "Agreement with SPIRAL DAPI reference annotations; "
            "these annotations are treated as reference labels, not "
            "assumed to be definitive ground truth."
        ),
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(output, file, indent=4)

    print("\nAdjusted Rand Index results")
    print("-" * 78)
    print(f"{'Reference':<18} {'Method':<18} {'ARI':>10} {'Spots':>10}")
    print("-" * 78)
    for result in results:
        print(
            f"{result['reference_annotation']:<18} "
            f"{result['clustering_method']:<18} "
            f"{result['ari']:>10.4f} "
            f"{result['n_spots_evaluated']:>10}"
        )
    print("-" * 78)
    print(f"\nSaved ARI results to: {output_path}")

if __name__ == "__main__":
    main()