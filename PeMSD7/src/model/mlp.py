import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """多层感知机 - 用于时空预测"""
    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, seq_length=20, dropout=0.1):
        super(MLP, self).__init__()
        self.num_nodes = num_nodes
        self.seq_length = seq_length
        
        # 输入维度：seq_length * input_dim (展平时间序列和特征)
        flat_input_dim = seq_length * input_dim
        
        layers = []
        prev_dim = flat_input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            prev_dim = hidden_dim
        
        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(prev_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x, adj=None):
        # x: [batch, seq_len, nodes, feat]
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        # 对每个节点展平时间序列
        # [batch, seq_len, nodes, feat] -> [batch, nodes, seq_len * feat]
        x = x.transpose(1, 2)  # [batch, nodes, seq_len, feat]
        x = x.reshape(batch_size, num_nodes, seq_len * feat_dim)
        
        h = x
        for layer in self.layers:
            h = self.activation(layer(h))
            h = self.dropout(h)
        output = self.output_layer(h)  # [batch, nodes, output_dim]
        
        return output