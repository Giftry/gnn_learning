import torch
import torch.nn as nn
import torch.nn.functional as F

from .gcn import GraphConvolution


class GRUGraphCell(nn.Module):
    """GRU-Graph 单元 - 结合 GRU 和图卷积"""

    def __init__(self, input_dim, hidden_dim, num_nodes):
        super(GRUGraphCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        
        # GRU-Graph 门控机制：使用图卷积替代全连接层
        # 更新门 z: 决定多少过去的信息被保留
        self.gc_z = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.linear_z = nn.Linear(hidden_dim, hidden_dim)
        
        # 重置门 r: 决定多少过去的信息被忽略
        self.gc_r = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.linear_r = nn.Linear(hidden_dim, hidden_dim)
        
        # 候选隐藏状态 h_tilde
        self.gc_h = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.linear_h = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, adj, h_prev):
        """
        Args:
            x: [batch, num_nodes, input_dim] - 当前时间步输入
            adj: [num_nodes, num_nodes] - 邻接矩阵
            h_prev: [batch, num_nodes, hidden_dim] - 上一时刻隐藏状态
        
        Returns:
            h_new: [batch, num_nodes, hidden_dim] - 当前时刻隐藏状态
        """
        # 合并输入和上一时刻隐藏状态
        combined = torch.cat([x, h_prev], dim=-1)  # [B, N, input+hidden]
        
        # 更新门 z
        z_gc = self.gc_z(combined, adj)
        z_linear = self.linear_z(h_prev)
        z = torch.sigmoid(z_gc + z_linear)  # [B, N, hidden]
        
        # 重置门 r
        r_gc = self.gc_r(combined, adj)
        r_linear = self.linear_r(h_prev)
        r = torch.sigmoid(r_gc + r_linear)  # [B, N, hidden]
        
        # 候选隐藏状态 h_tilde
        h_reset = r * h_prev  # 重置过去的信息
        combined_reset = torch.cat([x, h_reset], dim=-1)
        h_tilde_gc = self.gc_h(combined_reset, adj)
        h_tilde_linear = self.linear_h(h_reset)
        h_tilde = torch.tanh(h_tilde_gc + h_tilde_linear)  # [B, N, hidden]
        
        # 最终隐藏状态：结合保留的过去信息和新的候选状态
        h_new = (1 - z) * h_prev + z * h_tilde
        
        return h_new


class GRUGraph(nn.Module):
    """GRU-Graph 网络 - 结合 GRU 和图卷积，支持多步预测"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        """
        Args:
            num_nodes: 节点数量
            input_dim: 输入维度 (feat_dim，通常为1)
            hidden_dims: 隐藏层维度列表
            output_dim: 预测时间步长 (pred_length)
            dropout: Dropout比率
        """
        super(GRUGraph, self).__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        
        # 隐藏层维度
        h0 = hidden_dims[0] if len(hidden_dims) > 0 else 64
        
        self.gru_cell = GRUGraphCell(input_dim, h0, num_nodes)
        self.dropout = nn.Dropout(dropout)
        
        # 输出层：直接从 hidden_dim 预测 pred_length 步
        self.output_layer = nn.Linear(h0, output_dim)

    def forward(self, x, adj):
        """
        Args:
            x: 输入张量，形状为 [batch, n_his, num_nodes, feat_dim]
            adj: 邻接矩阵，形状为 [num_nodes, num_nodes]
        
        Returns:
            output: 输出张量
               - 如果 pred_length=1: [batch, num_nodes]
               - 如果 pred_length>1: [batch, num_nodes, pred_length]
        """
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        # 初始化隐藏状态
        h = torch.zeros(batch_size, num_nodes, self.gru_cell.hidden_dim, device=x.device)
        
        # 序列处理：遍历所有历史时间步
        for t in range(seq_len):
            x_t = x[:, t, :, :]  # [batch, nodes, feat]
            h = self.gru_cell(x_t, adj, h)
        
        # 输出预测：使用最后一个时间步的 hidden state
        h = self.dropout(h)
        output = self.output_layer(h)  # [batch, nodes, pred_length]
        
        # 如果 pred_length=1，squeeze 掉最后一维
        if self.output_dim == 1:
            output = output.squeeze(-1)  # [batch, nodes]
        
        return output


# 别名：TGCN 现在指向 GRUGraph（更标准的实现）
TGCN = GRUGraph
