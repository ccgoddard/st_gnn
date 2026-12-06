# Spatial Transcriptomics with Graph Neural Networks

An investigation into the application of Graph Neural Networks (GNNs) to spatial transcriptomics data, exploring whether incorporating spatial relationships improves the identification of spatially organized gene expression domains.

## Dataset

**Source:** [10x Genomics](https://www.10xgenomics.com/)

**Dataset:** Adult Mouse Brain Section 1 (Coronal), DAPI and Anti-NeuN.

The dataset contains approximately:
- 2,903 spatial observations (spots).
- 32,000+ measured genes.
- Two-dimensional spatial coordinates for each observation.

Preprocessing will include normalization, log transformation, and selection of the 3,000 most highly variable genes.

## Methodology

The planned analysis consists of the following stages:

1. **Preprocessing:** Process the expression matrix using Scanpy.
2. **Spatial graph construction:** Represent each tissue spot as a graph node, connecting nearby observations.
3. **Baseline:** Apply PCA to gene expression data and cluster the resulting representation.
4. **Graph Neural Network:** Implement a GCN using PyTorch and PyTorch Geometric.
5. **Evaluation:** Compare clustering results using metrics such as:
   - Silhouette Score
   - Davies–Bouldin Index
   - Adjusted Rand Index
6. **Visualization:** Examine the resulting spatial cluster distributions.
7. **Comparative Analysis:** Using the JSON files that store the evaluation data, compare methodologies.

## Technology Stack

- Python
- PyTorch
- PyTorch Geometric
- Scanpy
- AnnData
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Docker

## Project Formatting

The project is organized into a series of subdirectories. The raw data and results subdirectories are omitted from the git repository.
The src/ directory contains the main implementation of the project, it is described here:

src/
├── run-pipeline.py                 # Main entry point for executing the pipeline
│
├── pipeline/
│   ├── models/                     # GNN model implementations and related model components
│   │   └── gcn.py                  # Graph Convolutional Model classfile
│   │   └── __init__.py             # GNN model defs
│   │
│   └── baseline_pca.py             # Pipeline modules for preprocessing, training, and evaluation
│   └── build_graph.py              # Build K-NN graph and store in AnnData object
│   └── draw_clusters.py            # Overlay model clusters onto hires image
│   └── evaluate_ari.py             # Calcualte Adjusted Rand Index of model's clusters to manual annotations
│   └── evaluate_spatial.py         # Evaluate spatial coherence of cluster assignments with FNSC and Moran's I
│   └── train_gnn.py                # Train autoencoder, also returns various metrics to evaluate performance
│
└── utils/                          # Standalone scripts for supplementary or one-off tasks
    └── build_pyg_data.py           # Convert AnnData object into PyTorch Geometric data object
    └── draw_annotations.py         # Overlay manual annotation clusters onto hires image
    └── preprocess.py               # Process Visium data and store in AnnData object
    └── visualize_graph.py          # Overlay graph from build_graph.py onto hires image to confirm graph construction


## References

Dong, K. and Zhang, S. (2022). Deciphering spatial domains from spatially resolved transcriptomics with an adaptive graph attention auto-encoder. *Nature Communications*, 13, 1739.

https://doi.org/10.1038/s41467-022-29439-6

Ståhl, P. L., et al. (2016). Visualization and analysis of gene expression in tissue sections by spatial transcriptomics. *Science*, 353(6294), 78–82.

https://doi.org/10.1126/science.aaf2403

Guo, T., et al. (2023). SPIRAL: integrating and aligning spatially resolved transcriptomics data across different experiments, conditions, and technologies. *Genome Biology*, 24, 241.

https://doi.org/10.1186/s13059-023-03078-6

