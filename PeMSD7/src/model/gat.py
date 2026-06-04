import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layer import GraphAttentionLayer


class GAT(nn.Module):
    """图注意力网络 - 多头注意力"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.6, alpha=0.2, n_heads=4):
        super(GAT, self).__init__()
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.n_heads = n_heads

        layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        
        # 第一层：多头注意力
        if len(layer_dims) >= 2:
            head_layers = nn.ModuleList([
                GraphAttentionLayer(layer_dims[0], layer_dims[1] // n_heads, dropout=dropout, alpha=alpha)
                for _ in range(n_heads)
            ])
            layers.append(head_layers)
            
            # 后续层：单个注意力层
            for i in range(1, len(layer_dims) - 1):
                layers.append(GraphAttentionLayer(layer_dims[i], layer_dims[i + 1], dropout=dropout, alpha=alpha))
                
        self.layers = nn.ModuleList(layers)

    def forward(self, x, adj):
        h = x
        
        # 第一层：多头注意力
        if isinstance(self.layers[0], nn.ModuleList):
            head_outputs = []
            for head in self.layers[0]:
                head_outputs.append(head(h, adj))
            h = torch.cat(head_outputs, dim=-1)
            h = F.elu(h)
            h = F.dropout(h, self.dropout, training=self.training)
            
            # 后续层
            for i, layer in enumerate(self.layers[1:], 1):
                h = layer(h, adj)
                if i < len(self.layers) - 1:
                    h = F.elu(h)
                    h = F.dropout(h, self.dropout, training=self.training)
        else:
            # 单层注意力
            for i, layer in enumerate(self.layers):
                h = layer(h, adj)
                if i < len(self.layers) - 1:
                    h = F.elu(h)
                    h = F.dropout(h, self.dropout, training=self.training)
                    
        return h
