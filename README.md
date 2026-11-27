# Spatial Transcriptomics with Graph Neural Networks

An investigation into the application of Graph Neural Networks (GNNs) to spatial transcriptomics data, exploring whether incorporating spatial relationships improves the identification of spatially organized gene expression domains.

## Project Overview

Spatial transcriptomics combines gene expression measurements with spatial information about their locations within tissue. This provides an opportunity to investigate not only which genes are expressed, but also how expression patterns relate to tissue organization.

This project investigates whether graph-based neural network approaches can improve clustering of spatial transcriptomics data compared with conventional methods that rely exclusively on gene expression.

The project uses the Adult Mouse Brain Section 1 (Coronal) dataset from 10x Genomics.

## Research Question

Does incorporating spatial information through graph neural networks improve the separation and spatial organization of gene expression domains compared with conventional expression-based clustering?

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
2. **Spatial graph construction:** Represent each tissue spot as a graph node, connecting spatially nearby observations.
3. **Baseline:** Apply PCA to gene expression data and cluster the resulting representation.
4. **Graph Neural Network:** Implement a GNN using PyTorch and PyTorch Geometric.
5. **Evaluation:** Compare clustering results using metrics such as:
   - Silhouette Score
   - Davies–Bouldin Index
   - Adjusted Rand Index
   - Spatial neighbor agreement
6. **Visualization:** Examine the resulting spatial cluster distributions.

A comparison between Graph Convolutional Networks (GCNs) and Graph Attention Networks (GATs) is a potential extension.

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

## Project Structure

```text
st_gnn/
├── data/               # Dataset files (not tracked by Git)
├── results/            # Generated outputs (not tracked by Git)
├── src/                # Source code
├── notebooks/          # Exploratory analysis
├── Dockerfile          # Container configuration
├── docker-compose.yml  # Docker Compose configuration
├── requirements.txt    # Python dependencies
└── README.md
```

## Status

Project currently in development.

## References

Dong, K. and Zhang, S. (2022). Deciphering spatial domains from spatially resolved transcriptomics with an adaptive graph attention auto-encoder. *Nature Communications*, 13, 1739.

https://doi.org/10.1038/s41467-022-29439-6

Ståhl, P. L., et al. (2016). Visualization and analysis of gene expression in tissue sections by spatial transcriptomics. *Science*, 353(6294), 78–82.

https://doi.org/10.1126/science.aaf2403

