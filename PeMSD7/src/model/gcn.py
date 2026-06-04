import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layer import GraphConvolution, ResidualGraphConvolution


class GCN(nn.Module):
    """图卷积神经网络"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.2):
        super(GCN, self).__init__()
        self.num_nodes = num_nodes
        layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(layer_dims) - 1):
            layers.append(GraphConvolution(layer_dims[i], layer_dims[i + 1]))
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
        return h


class ResGCN(nn.Module):
    """带残差连接的图卷积神经网络"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        super(ResGCN, self).__init__()
        self.num_nodes = num_nodes
        layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(layer_dims) - 1):
            layers.append(ResidualGraphConvolution(layer_dims[i], layer_dims[i + 1], dropout=dropout))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, adj):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
        return h
