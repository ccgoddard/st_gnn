from pathlib import Path
import argparse
import json
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.patches import Circle, Patch

def get_spatial_scale_factors(json_path):
    """Read hires scale factor and Visium spot diameter from 10x JSON."""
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
    spot_diameter_hires,
    output_path,
    spot_scale=1.0
):
    """Draw annotated Visium spots over the tissue image."""
    categories = sorted(annotations[annotation_column].dropna().unique())
    cmap = plt.get_cmap("tab20", len(categories))
    colors = cmap(np.arange(len(categories)))
    color_by_category = dict(zip(categories, colors))

    x = annotations["y"].to_numpy(dtype=float) * scale_factor
    y = annotations["x"].to_numpy(dtype=float) * scale_factor

    radius = (spot_diameter_hires * spot_scale) / 2.0
    values = annotations[annotation_column].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(image)

    # Draw each spot with the nominal Visium capture diameter.
    for category in categories:
        mask = values == category
        for spot_x, spot_y in zip(x[mask], y[mask]):
            ax.add_patch(
                Circle(
                    (spot_x, spot_y),
                    radius=radius,
                    facecolor=color_by_category[category],
                    edgecolor="none",
                    alpha=0.95,
                )
            )
    legend_handles = [
        Patch(
            facecolor=color_by_category[category],
            edgecolor="none",
            label=f"{category} (n={(values == category).sum()})",
        )
        for category in categories
    ]

    ax.set_title(f"Spatial annotations: {annotation_column}", fontsize=15)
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
        "--spot-diameter",
        type=float,
        default=None,
        help=(
            "Manually specify the Visium spot diameter in full-resolution "
            "pixels. By default, it is read from scalefactors_json.json."
        ),
    )
    parser.add_argument(
        "--spot-scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to the displayed spot diameter. 1.0 uses "
            "the nominal diameter; slightly larger values can close small gaps."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/annotations",
        help="Directory in which to save the annotation plots."
    )
    args = parser.parse_args()
    if args.spot_scale <= 0:
        parser.error("--spot-scale must be greater than zero.")

    # Load the tissue image.
    image = Image.open(args.image).convert("RGB")
    print(f"Loaded tissue image: {image.size[0]} x {image.size[1]} pixels")

    hires_scale, spot_diameter_hires = get_spatial_scale_factors(args.scalefactors)
    # Allow either scale-factor or spot-diameter override independently.
    if args.scale_factor is not None: hires_scale = args.scale_factor
    if args.spot_diameter is not None: spot_diameter_hires = args.spot_diameter * hires_scale

    spot_diameter_hires *= 1.0
    print(f"Using hires spot diamter: {spot_diameter_hires:.2f} pixels")

    # Load and match the supplemental annotations.
    annotations = load_annotations(args.coord, args.meta)

    # Convert supplemental full-resolution coordinates
    # into high-resolution image coordinates.
    x_scaled = annotations["x"].to_numpy(dtype=float) * hires_scale
    y_scaled = annotations["y"].to_numpy(dtype=float) * hires_scale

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
        scale_factor=hires_scale,
        spot_diameter_hires=spot_diameter_hires,
        output_path=output_dir / "annotations_region.png",
        spot_scale=args.spot_scale
    )

    # Generate detailed annotation overlay.
    draw_overlay(
        image=image,
        annotations=annotations,
        annotation_column="celltype_new",
        scale_factor=hires_scale,
        spot_diameter_hires=spot_diameter_hires,
        output_path=output_dir / "annotations_celltype_new.png",
        spot_scale=args.spot_scale
    )

    print("\nAnnotation overlays completed.")

if __name__ == "__main__":
    main()