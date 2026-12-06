"""
Master experiment runner for the spatial transcriptomics GNN project.
"""
from pathlib import Path
from itertools import product
import argparse
import json
import subprocess
import sys
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = Path(
    "data/processed/mouse_brain_processed.h5ad"
)


def create_experiment_id(
    k,
    clusters,
    seed,
    pca_components,
    hidden_dim,
    embedding_dim,
    epochs,
    learning_rate
):
    """Generate a descriptive experiment directory name."""
    lr_string = str(learning_rate).replace(".", "p")
    return (
        f"k{k}_"
        f"clusters{clusters}_"
        f"seed{seed}_"
        f"pca{pca_components}_"
        f"hidden{hidden_dim}_"
        f"embed{embedding_dim}_"
        f"epochs{epochs}_"
        f"lr{lr_string}"
    )

def run_step(command, log_handle, description):
    """Execute a pipeline step and record its output."""
    print(f"\n{'=' * 65}")
    print(description)
    print("=" * 65)
    log_handle.write(
        f"\n\n{'=' * 65}\n"
        f"{description}\n"
        f"{'=' * 65}\n"
    )
    log_handle.flush()

    try:
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=True
        )

    except subprocess.CalledProcessError as error:
        print(f"\nPipeline failed during: {description}")
        print(f"Exit code: {error.returncode}")
        raise RuntimeError(
            "Check the experiment's pipeline.log for details."
        ) from error

    print(f"Completed: {description}")


def run_experiment(config, input_path, image, scalefactors, overwrite=False):
    experiment_id = create_experiment_id(**config)
    processed_dir = (
        PROJECT_ROOT /
        "data" /
        "processed" /
        experiment_id
    )
    results_dir = (
        PROJECT_ROOT /
        "results" /
        experiment_id
    )

    # Prevent accidental overwriting of previous experiments.
    if processed_dir.exists() or results_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Experiment already exists: {experiment_id}\n"
                "Use --overwrite to replace it."
            )
        if processed_dir.exists():
            shutil.rmtree(processed_dir)
        if results_dir.exists():
            shutil.rmtree(results_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    # Define experiment-specific files.
    graph_path = processed_dir / "spatial_graph.h5ad"
    pca_path = processed_dir / "pca_baseline.h5ad"
    gcn_path = processed_dir / "gcn_results.h5ad"
    log_path = results_dir / "pipeline.log"
    # Save configuration.
    config_path = results_dir / "run_config.json"

    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4)

    print(f"\nStarting experiment: {experiment_id}")
    print(f"Processed data: {processed_dir}")
    print(f"Results: {results_dir}")

    python = sys.executable
    with open(log_path, "w", encoding="utf-8") as log_handle:
        # 1. Build spatial graph
        command = [
            python,
            "src/pipeline/build_graph.py",
            "--input",
            str(input_path),
            "--output",
            str(graph_path),
            "--k",
            str(config["k"])
        ]
        run_step(
            command,
            log_handle,
            "Step 1: Building spatial graph"
        )

        # 2. PCA baseline
        command = [
            python,
            "src/pipeline/baseline_pca.py",
            "--input",
            str(graph_path),
            "--output",
            str(pca_path),
            "--n-components",
            str(config["pca_components"]),
            "--n-clusters",
            str(config["clusters"]),
            "--seed",
            str(config["seed"]),
            "--results-dir",
            str(results_dir)
        ]
        run_step(
            command,
            log_handle,
            "Step 2: Running PCA baseline"
        )

        # 3. GCN training
        command = [
            python,
            "src/pipeline/train_gnn.py",
            "--input",
            str(graph_path),
            "--output",
            str(gcn_path),
            "--n-clusters",
            str(config["clusters"]),
            "--hidden-dim",
            str(config["hidden_dim"]),
            "--embedding-dim",
            str(config["embedding_dim"]),
            "--epochs",
            str(config["epochs"]),
            "--learning-rate",
            str(config["learning_rate"]),
            "--seed",
            str(config["seed"]),
            "--results-dir",
            str(results_dir)
        ]
        run_step(
            command,
            log_handle,
            "Step 3: Training GCN"
        )

        # 4. Spatial coherence evaluation
        command = [
            python,
            "src/pipeline/evaluate_spatial.py",
            "--graph-input",
            str(graph_path),
            "--pca-input",
            str(pca_path),
            "--gcn-input",
            str(gcn_path),
            "--output",
            str(results_dir / "spatial_metrics.json")
        ]
        run_step(
            command,
            log_handle,
            "Step 4: Evaluating spatial coherence"
        )

        # 5. Compare PCA and GCN clusters with SPIRAL reference annotations.
        command = [
            python,
            "src/pipeline/evaluate_ari.py",
            "--metadata",
            str(PROJECT_ROOT / "data" / "supplemental" / "10X_DAPI_meta.csv"),
            "--pca",
            str(pca_path),
            "--gcn",
            str(gcn_path),
            "--output",
            str(results_dir / "ari_metrics.json"),
        ]
        run_step(
            command,
            log_handle,
            "Step 5: Evaluating agreement with SPIRAL annotations (ARI)"
        )

        # 6. Create cluster overlays on the original tissue image.
        command = [
            python,
            "src/pipeline/draw_clusters.py",
            "--baseline",
            str(DEFAULT_INPUT),
            "--pca",
            str(pca_path),
            "--gcn",
            str(gcn_path),
            "--image",
            str(image),
            "--scalefactors",
            str(scalefactors),
            "--output-dir",
            str(results_dir / "cluster_overlays")
        ]
        run_step(
            command,
            log_handle,
            "Step 5: Creating hi-res image overlays of PCA and GCN results."
        )

    print(f"\nExperiment completed: {experiment_id}")
    print(f"Results saved to: {results_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    # Input dataset.
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )
    # Experimental parameters.
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[6]
    )
    parser.add_argument(
        "--cluster-values",
        type=int,
        nargs="+",
        default=[8]
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42]
    )
    parser.add_argument(
        "--pca-components-values",
        type=int,
        nargs="+",
        default=[50]
    )
    parser.add_argument(
        "--hidden-dim-values",
        type=int,
        nargs="+",
        default=[128]
    )
    parser.add_argument(
        "--embedding-dim-values",
        type=int,
        nargs="+",
        default=[50]
    )
    parser.add_argument(
        "--epochs-values",
        type=int,
        nargs="+",
        default=[200]
    )
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=[0.001]
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing experiment directories."
    )
    parser.add_argument(
        "--image",
        default="data/raw/mousebrain/spatial/tissue_hires_image.png",
        help="Path to the original high-resolution tissue image."
    )
    parser.add_argument(
        "--scalefactors",
        default="data/raw/mousebrain/spatial/scalefactors_json.json",
        help="Path to the 10x scalefactors JSON."
    )
    args = parser.parse_args()

    input_path = (
        args.input
        if args.input.is_absolute()
        else PROJECT_ROOT / args.input
    )
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    # Generate all parameter combinations.
    parameter_combinations = product(
        args.k_values,
        args.cluster_values,
        args.seeds,
        args.pca_components_values,
        args.hidden_dim_values,
        args.embedding_dim_values,
        args.epochs_values,
        args.learning_rates
    )
    experiments = []

    for combination in parameter_combinations:
        config = {
            "k": combination[0],
            "clusters": combination[1],
            "seed": combination[2],
            "pca_components": combination[3],
            "hidden_dim": combination[4],
            "embedding_dim": combination[5],
            "epochs": combination[6],
            "learning_rate": combination[7]
        }
        experiments.append(config)

    print("\nExperiment configuration")
    print("-" * 45)
    print(f"Total experiments: {len(experiments)}")
    print(
        f"K values: {args.k_values}"
    )
    print(
        f"Cluster values: {args.cluster_values}"
    )
    print(
        f"Seeds: {args.seeds}"
    )
    print("-" * 45)

    # Run experiments sequentially.
    for index, config in enumerate(experiments, start=1):
        print(
            f"\nExperiment {index}/{len(experiments)}"
        )
        run_experiment(config, input_path, args.image, args.scalefactors, overwrite=args.overwrite)
    print("\nAll experiments completed successfully.")

if __name__ == "__main__":
    main()