"""
Graph Convolutional Network encoder and expression decoder.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv

class GCNAutoencoder(nn.Module):
    """GCN that learns spot embeddings by reconstructing gene expression."""
    def __init__(self,
                 input_dim,
                 hidden_dim=128,
                 embeddings_dim=50,
                 dropout=0.2
                 ):
        super().__init__()
        # Graph convolutional encoder
        self.conv1 = GCNConv(input_dim,
                             hidden_dim)
        self.conv2 = GCNConv(hidden_dim,
                             embeddings_dim)
        # Expression reconstruction decoder
        self.decoder = nn.Linear(embeddings_dim,
                                 input_dim)
        self.dropout = dropout

    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x,
                      p=self.dropout,
                      training=self.training)
        z = self.conv2(x, edge_index)
        return z

    def forward(self, x, edge_index):
        z = self.encode(x,
                        edge_index)
        reconstructed = self.decoder(z)
        return reconstructed, z