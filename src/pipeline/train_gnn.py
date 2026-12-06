"""
Train a GCN autoencoder for spatial transcriptomics.

Accepts args for number of clusters"
    python ./train_gnn.py --n-clusters 8
"""
from pathlib import Path
import argparse
import json
import random
import numpy as np
import scanpy as sc
import torch
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from scipy.sparse import csr_matrix
from models.gcn import GCNAutoencoder

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_graph(input_path, device):
    adata = sc.read_h5ad(input_path)
    if "spatial_connectivities" not in adata.obsp:
        raise ValueError(
            "Spatial graph not found."
            "Run src/build_graph.py first."
        )
    # Convert expression matrix into dense array
    if hasattr(adata.X, "toarray"):
        X = adata.X.toarray()
    else:
        X = np.asarray(adata.X)

    x = torch.tensor(X, dtype=torch.float32, device=device)

    # Convert adjacency matrix into PyG edge_index
    adjacency = adata.obsp["spatial_connectivities"].tocoo()
    edge_index = torch.tensor(
        np.vstack((adjacency.row, adjacency.col)),
        dtype=torch.long,
        device=device
    )
    return adata, x, edge_index

def train_model(x,
                edge_index,
                hidden_dim=128,
                embeddings_dim=50,
                epochs=200,
                learning_rate=0.001,
                seed=42):
    
    model = GCNAutoencoder(input_dim=x.shape[1],
                           hidden_dim=hidden_dim,
                           embeddings_dim=embeddings_dim
                           ).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate)
    loss_history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        reconstructed, z = model(x, edge_index)
        # Reconstruct normalized gene expression
        loss = torch.mean((reconstructed-x)**2)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if (epoch+1)%20==0:
            print(
                f"Epoch [{epoch+1}/{epochs}]"
                f"Loss: {loss.item():.6f}"
            )
    
    # Extract final embeddings
    model.eval()
    with torch.no_grad():
        z = model.encode(x, edge_index)
    embeddings = z.cpu().numpy()
    return model, embeddings, loss_history

def cluster_embeddings(embeddings, n_clusters, seed=42):
    kmeans = KMeans(n_clusters=n_clusters,
                    n_init=20,
                    random_state=seed)
    labels = kmeans.fit_predict(embeddings)
    return labels

def evaluate_clusterings(embeddings, labels):
    metrics = {
        "silhouette_score": float(silhouette_score(
            embeddings, labels
        )),
        "davies_bouldin_score": float(davies_bouldin_score(
            embeddings, labels
        )),
        "calinski_harabasz_score": float(calinski_harabasz_score(
            embeddings, labels
        ))
    }
    return metrics

def plot_clusters(adata, labels, output_path):
    spatial = np.asarray(adata.obsm["spatial"])
    fig, ax = plt.subplots(figsize=(9,9))
    scatter = ax.scatter(
        spatial[:,0],
        spatial[:,1],
        c=labels,
        cmap="tab20",
        s=8
    )
    ax.set_title("GCN + K-means Spatial Clusters")
    ax.set_xlabel("Pixel column")
    ax.set_ylabel("Pixel row")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.legend(*scatter.legend_elements(),
              title="Cluster",
              loc="best")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_training_loss(loss_history, output_path):
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(loss_history)
    ax.set_title("GCN Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Square Error (MSE)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",
                        type=Path,
                        default=Path("data/processed/mouse_brain_processed.h5ad"))
    parser.add_argument("--output",
                        type=Path,
                        default=Path("data/processed/mouse_brain_gcn.h5ad"))
    parser.add_argument("--results-dir",
                        type=Path,
                        default=Path("results"))
    parser.add_argument("--n-clusters",
                        type=int,
                        required=True)
    parser.add_argument("--hidden-dim",
                        type=int,
                        default=128)
    parser.add_argument("--embedding-dim",
                        type=int,
                        default=50)
    parser.add_argument("--epochs",
                        type=int,
                        default=200)
    parser.add_argument("--learning-rate",
                        type=float,
                        default=0.001)
    parser.add_argument("--seed",
                        type=int,
                        default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load features and graph
    adata, x, edge_index = load_graph(args.input, device)
    print("\nLoaded graph:")
    print(f"Spots: {x.shape[0]}")
    print(f"Features: {x.shape[1]}")
    print(f"Directed edges: {edge_index.shape[1]}")

    # Train GCN.
    model, embeddings, loss_history = train_model(
        x,
        edge_index,
        hidden_dim=args.hidden_dim,
        embeddings_dim=args.embedding_dim,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed
    )

    # Cluster learned embeddings.
    labels = cluster_embeddings(
        embeddings,
        n_clusters=args.n_clusters,
        seed=args.seed
    )

    # Evaluate clustering.
    metrics = evaluate_clusterings(embeddings, labels)

    # Store embeddings and cluster assignments.
    adata.obsm["X_gcn"] = embeddings
    adata.obs["gcn_kmeans"] = labels.astype(str)
    adata.uns["gcn_parameters"] = {
        "hidden_dim": args.hidden_dim,
        "embedding_dim": args.embedding_dim,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "n_clusters": args.n_clusters,
        "seed": args.seed
    }

    # Save AnnData results.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.output)

    # Save model weights.
    model_path = Path(args.output.parent / "gcn_model.pt")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)

    # Save evaluation metrics.
    metrics_path = Path(args.results_dir / "gcn_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)

    # Generate visualizations.
    plot_clusters(adata, labels, Path(args.results_dir / "gcn_clusters.png"))
    plot_training_loss(loss_history, Path(args.results_dir / "gcn_training_loss.png"))

    # Print summary.
    print("\nGCN clustering metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nCluster sizes:")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        print(f"Cluster {cluster}: {count} spots")

if __name__ == "__main__":
    main()