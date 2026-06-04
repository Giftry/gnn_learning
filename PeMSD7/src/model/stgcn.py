import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layer import GraphConvolution, TemporalConvLayer


class STGCNBlock(nn.Module):
    """STGCN时空块 - 时间卷积 + 图卷积 + 时间卷积"""

    def __init__(self, in_channels, spatial_channels, out_channels, num_nodes, dropout=0.1):
        super(STGCNBlock, self).__init__()
        self.temporal1 = TemporalConvLayer(in_channels, out_channels, kernel_size=3, dropout=dropout)
        self.graph_conv = GraphConvolution(out_channels, spatial_channels)
        self.temporal2 = TemporalConvLayer(spatial_channels, out_channels, kernel_size=3, dropout=dropout)
        self.ln = nn.LayerNorm([num_nodes, out_channels])

    def forward(self, x, adj):
        # x: [batch, seq_len, nodes, feat]
        residual = x
        
        # 第一层时间卷积
        x = self.temporal1(x)
        
        # 图卷积（需要调整维度）
        x = x.transpose(1, 2)  # [batch, nodes, seq_len, feat]
        batch_size, num_nodes, seq_len, feat_dim = x.shape
        x = x.reshape(batch_size, num_nodes, seq_len * feat_dim)
        x = self.graph_conv(x, adj)
        x = x.reshape(batch_size, num_nodes, seq_len, -1)
        x = x.transpose(1, 2)  # [batch, seq_len, nodes, feat]
        
        x = F.relu(x)
        
        # 第二层时间卷积
        x = self.temporal2(x)
        
        # 残差连接
        if residual.shape[-1] != x.shape[-1]:
            residual = F.pad(residual, (0, x.shape[-1] - residual.shape[-1]))
            
        x = x + residual
        x = self.ln(x)
        
        return x


class STGCN(nn.Module):
    """时空图卷积网络"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        super(STGCN, self).__init__()
        self.num_nodes = num_nodes
        
        self.block1 = STGCNBlock(input_dim, hidden_dims[0], hidden_dims[1], num_nodes, dropout=dropout)
        self.block2 = STGCNBlock(hidden_dims[1], hidden_dims[1], hidden_dims[2], num_nodes, dropout=dropout)
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dims[2], hidden_dims[2] // 2)
        self.fc2 = nn.Linear(hidden_dims[2] // 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        h = self.block1(x, adj)
        h = self.block2(h, adj)
        
        # 取最后一个时间步
        h = h[:, -1, :, :]  # [batch, nodes, feat]
        
        h = self.dropout(h)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        output = self.fc2(h)
        
        return output
