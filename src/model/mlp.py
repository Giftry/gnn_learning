import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """多层感知机 - 用于时空预测，支持多步预测"""
    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        """
        Args:
            num_nodes: 节点数量
            input_dim: 历史时间步长 n_his
            hidden_dims: 隐藏层维度列表
            output_dim: 预测时间步长 pred_length
            dropout: Dropout比率
        """
        super(MLP, self).__init__()
        self.num_nodes = num_nodes
        self.n_his = input_dim  # input_dim 就是 n_his
        self.pred_length = output_dim  # output_dim 就是 pred_length
        
        # 输入维度：n_his * feat_dim (假设 feat_dim=1)
        flat_input_dim = input_dim  # n_his * 1 = n_his
        
        layers = []
        prev_dim = flat_input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            prev_dim = hidden_dim
        
        self.layers = nn.ModuleList(layers)
        # 输出层：支持多步预测
        self.output_layer = nn.Linear(prev_dim, output_dim)  # 直接输出 pred_length 个值
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x, adj=None):
        """
        Args:
            x: 输入张量，形状为 [batch, n_his, num_nodes, feat_dim]
            adj: 邻接矩阵 (MLP 不需要)
        
        Returns:
            output: 输出张量
               - 如果 pred_length>1: [batch, nodes, pred_length]
               - 如果 pred_length=1: [batch, nodes]
        """
        batch_size, n_his, num_nodes, feat_dim = x.shape
        
        # 对每个节点展平时间序列
        # [batch, n_his, nodes, feat] -> [batch, nodes, n_his * feat]
        x = x.transpose(1, 2)  # [batch, nodes, n_his, feat]
        x = x.reshape(batch_size, num_nodes, n_his * feat_dim)
        
        h = x
        for layer in self.layers:
            h = self.activation(layer(h))
            h = self.dropout(h)
        
        # 输出层
        output = self.output_layer(h)  # [batch, nodes, pred_length]
        
        # 如果 pred_length=1，squeeze 掉最后一维
        if self.pred_length == 1:
            output = output.squeeze(-1)  # [batch, nodes]
        
        return output
