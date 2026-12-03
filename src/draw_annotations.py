from pathlib import Path
import argparse
import json
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

def get_hires_scale_factor(json_path):
    """Read tissue_hires_scalef from the 10x scalefactors JSON."""
    with open(json_path, "r") as file:
        scalefactors = json.load(file)
    scale = float(scalefactors["tissue_hires_scalef"])
    print(f"Using high-resolution scale factor: {scale}")
    return scale

def load_annotations(coord_path, meta_path):
    """Load and match supplemental coordinates and annotations."""
    coords = pd.read_csv(coord_path, index_col=0)
    metadata = pd.read_csv(meta_path, index_col=0)

    required_coord_columns = {"x", "y"}
    required_meta_columns = {"region", "celltype_new"}

    if not required_coord_columns.issubset(coords.columns):
        raise ValueError(
            f"Coordinate file must contain columns: {required_coord_columns}"
        )

    if not required_meta_columns.issubset(metadata.columns):
        raise ValueError(
            f"Metadata file must contain columns: {required_meta_columns}"
        )

    # Match annotations to coordinates using spot IDs.
    annotations = coords.join(
        metadata[["region", "celltype_new"]],
        how="inner",
        validate="one_to_one"
    )

    if len(annotations) != len(coords):
        missing = coords.index.difference(metadata.index)
        raise ValueError(
            f"Could not find annotations for {len(missing)} coordinate spots."
        )

    print(f"Loaded {len(annotations)} annotated spots.")
    return annotations

def draw_overlay(
    image,
    annotations,
    annotation_column,
    scale_factor,
    output_path
):
    """Draw annotated Visium spots over the tissue image."""
    categories = sorted(annotations[annotation_column].dropna().unique())
    cmap = plt.get_cmap("tab20", len(categories))
    fig, ax = plt.subplots(figsize=(12, 12))

    # Display the original tissue image.
    ax.imshow(image)

    # Plot each annotation category separately.
    for index, category in enumerate(categories):
        subset = annotations[annotations[annotation_column] == category]
        # Apply the same rotation and reflection to spot coordinates.
        x = subset["y"].to_numpy() * scale_factor
        y = subset["x"].to_numpy() * scale_factor

        ax.scatter(
            x,
            y,
            s=13,
            color=cmap(index),
            label=f"{category} (n={len(subset)})",
            alpha=0.85,
            edgecolors="black",
            linewidths=0.15
        )
    ax.set_title(
        f"Spatial annotations: {annotation_column}",
        fontsize=15
    )

    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=9,
        frameon=True,
        title=annotation_column
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Overlay SPIRAL DAPI annotations on a Visium tissue image.")
    parser.add_argument(
        "--coord",
        required=True,
        help="Path to 10X_DAPI_coord.csv"
    )
    parser.add_argument(
        "--meta",
        required=True,
        help="Path to 10X_DAPI_meta.csv"
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to tissue_hires_image.png"
    )
    parser.add_argument(
        "--scalefactors",
        required=True,
        help="Path to scalefactors_json.json"
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=None,
        help="Manually specify the high-resolution scale factor."
    )
    parser.add_argument(
        "--output-dir",
        default="results/annotations",
        help="Directory in which to save the annotation plots."
    )
    args = parser.parse_args()

    # Load the tissue image.
    image = Image.open(args.image).convert("RGB")
    print(f"Loaded tissue image: {image.size[0]} x {image.size[1]} pixels")

    # Load the processed AnnData object and retrieve the scale factor.
    if args.scale_factor is not None:
        scale_factor = args.scale_factor
    else:
        scale_factor = get_hires_scale_factor(args.scalefactors)

    # Load and match the supplemental annotations.
    annotations = load_annotations(args.coord, args.meta)

    # Convert supplemental full-resolution coordinates
    # into high-resolution image coordinates.
    x_scaled = annotations["x"].to_numpy() * scale_factor
    y_scaled = annotations["y"].to_numpy() * scale_factor

    # Check that the coordinates fall within the image.
    outside = (
        (x_scaled < 0)
        | (x_scaled >= image.width)
        | (y_scaled < 0)
        | (y_scaled >= image.height)
    )

    if outside.any():
        print(
            f"WARNING: {outside.sum()} spots fall outside "
            "the tissue image boundaries."
        )
    else:
        print("All spot coordinates fall within the image boundaries.")

    # Create output directory.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate broad anatomical/domain annotation overlay.
    draw_overlay(
        image=image,
        annotations=annotations,
        annotation_column="region",
        scale_factor=scale_factor,
        output_path=output_dir / "annotations_region.png"
    )

    # Generate detailed annotation overlay.
    draw_overlay(
        image=image,
        annotations=annotations,
        annotation_column="celltype_new",
        scale_factor=scale_factor,
        output_path=output_dir / "annotations_celltype_new.png"
    )

    print("\nAnnotation overlays completed.")

if __name__ == "__main__":
    main()