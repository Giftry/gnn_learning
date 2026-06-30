import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """空间注意力机制：学习节点之间的关系权重"""

    def __init__(self, hidden_dim, threshold=0.1, dropout=0.1):
        super(SpatialAttention, self).__init__()
        self.W_q = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_k = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_v = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_o = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.threshold = threshold
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, x, adj):
        """
        Args:
            x: [batch, time_steps, num_nodes, hidden_dim]
            adj: [num_nodes, num_nodes] - 邻接矩阵
        Returns:
            out: [batch, time_steps, num_nodes, hidden_dim]
        """
        batch_size, T, N, C = x.shape
        x_flat = x.reshape(batch_size * T, N, C)

        Q = torch.matmul(x_flat, self.W_q)
        K = torch.matmul(x_flat, self.W_k)
        V = torch.matmul(x_flat, self.W_v)

        d_k = Q.size(-1)
        attention_scores = torch.matmul(Q, K.transpose(1, 2)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

        if adj is not None:
            adj_expanded = adj.unsqueeze(0).repeat(batch_size * T, 1, 1)
            mask = adj_expanded >= self.threshold
            attention_scores = attention_scores.masked_fill(~mask, -1e9)

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        out = torch.matmul(attention_weights, V)
        out = torch.matmul(out, self.W_o)
        out = out.reshape(batch_size, T, N, C)

        return out


class TemporalAttention(nn.Module):
    """时间注意力机制：学习不同时间步的重要性"""

    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.W_q = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_k = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_v = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.W_o = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, x):
        """
        Args:
            x: [batch, time_steps, num_nodes, hidden_dim]
        Returns:
            out: [batch, time_steps, num_nodes, hidden_dim]
        """
        batch_size, T, N, C = x.shape

        x_flat = x.permute(0, 2, 1, 3).reshape(batch_size * N, T, C)

        Q = torch.matmul(x_flat, self.W_q)
        K = torch.matmul(x_flat, self.W_k)
        V = torch.matmul(x_flat, self.W_v)

        d_k = Q.size(-1)
        attention_scores = torch.matmul(Q, K.transpose(1, 2)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

        attention_weights = F.softmax(attention_scores, dim=-1)

        out = torch.matmul(attention_weights, V)
        out = torch.matmul(out, self.W_o)

        out = out.reshape(batch_size, N, T, C).permute(0, 2, 1, 3)
        return out


class SpatioTemporalAttentionBlock(nn.Module):
    """整合空间和时间注意力的时空注意力块"""

    def __init__(self, num_nodes, hidden_dim, dropout=0.1):
        super(SpatioTemporalAttentionBlock, self).__init__()
        self.spatial_attention = SpatialAttention(hidden_dim, threshold=0.1)
        self.temporal_attention = TemporalAttention(hidden_dim)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        """
        Args:
            x: [batch, time_steps, num_nodes, hidden_dim]
            adj: [num_nodes, num_nodes]
        Returns:
            out: [batch, time_steps, num_nodes, hidden_dim]
        """
        spatial_out = self.spatial_attention(x, adj)
        temporal_out = self.temporal_attention(x)

        out = x + self.alpha * spatial_out + self.beta * temporal_out
        out = self.dropout(out)

        return out


class TemporalConv(nn.Module):
    """时间卷积：在时间维度上做1D卷积"""

    def __init__(self, input_dim, output_dim, kernel_size=3, dropout=0.1):
        super(TemporalConv, self).__init__()
        self.conv = nn.Conv2d(
            in_channels=input_dim,
            out_channels=output_dim,
            kernel_size=(kernel_size, 1),
            padding=(0, 0)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: [batch, channels, time_steps, num_nodes]
        Returns:
            [batch, output_dim, time_steps - kernel_size + 1, num_nodes]
        """
        x = self.conv(x)
        x = torch.relu(x)
        x = self.dropout(x)
        return x


class ASTGCN_Block(nn.Module):
    """ASTGCN 块：时间卷积 + 时空注意力 + 残差连接"""

    def __init__(self, in_channels, out_channels, num_nodes, Kt=3, dropout=0.1):
        super(ASTGCN_Block, self).__init__()
        self.temporal_conv1 = TemporalConv(in_channels, out_channels, Kt, dropout)
        self.temporal_conv2 = TemporalConv(out_channels, out_channels, Kt, dropout)
        self.spatio_temporal_attention = SpatioTemporalAttentionBlock(num_nodes, out_channels)
        self.layer_norm = nn.LayerNorm([out_channels, num_nodes])
        self.dropout = nn.Dropout(dropout)
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)) if in_channels != out_channels else None

    def forward(self, x, adj):
        """
        Args:
            x: [batch, channels, time_steps, num_nodes]
            adj: [num_nodes, num_nodes]
        Returns:
            x: [batch, out_channels, time_steps - 2*(Kt-1), num_nodes]
        """
        residual = x

        x = self.temporal_conv1(x)

        x_for_attention = x.permute(0, 2, 3, 1)
        x_attended = self.spatio_temporal_attention(x_for_attention, adj)
        x = x_attended.permute(0, 3, 1, 2)

        x = self.temporal_conv2(x)

        if self.residual_conv is not None:
            residual = self.residual_conv(residual)

        if residual.size(2) != x.size(2):
            time_diff = residual.size(2) - x.size(2)
            start = time_diff // 2
            end = start + x.size(2)
            residual = residual[:, :, start:end, :]

        x = x + residual
        x = self.layer_norm(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        x = self.dropout(x)

        return x


class ASTGCN(nn.Module):
    """注意力时空图卷积网络 (ASTGCN)

    架构特点:
    - 多个 ASTGCN_Block 堆叠
    - 每个 Block: Temporal Conv → Spatio-Temporal Attention → Temporal Conv
    - 使用 QKV-based 注意力机制
    """

    def __init__(self, num_nodes, input_dim, hidden_dim, output_dim, Kt=3, dropout=0.1):
        """
        Args:
            num_nodes: 节点数量
            input_dim: 输入特征维度 (通常为1)
            hidden_dim: 隐藏层通道维度
            output_dim: 输出维度 (预测时间步长)
            Kt: 时间卷积核大小
            dropout: Dropout 比率
        """
        super(ASTGCN, self).__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        self.Kt = Kt

        self.st_conv = ASTGCN_Block(
            in_channels=input_dim,
            out_channels=hidden_dim,
            num_nodes=num_nodes,
            Kt=Kt,
            dropout=dropout
        )

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, adj):
        """
        Args:
            x: 输入张量 [batch, n_his, num_nodes, feat_dim]
            adj: 归一化邻接矩阵 [num_nodes, num_nodes]
        Returns:
            output: [batch, num_nodes] 或 [batch, num_nodes, output_dim]
        """
        x = x.permute(0, 3, 1, 2)
        x = self.st_conv(x, adj)
        x = x[:, :, -1, :]
        x = x.permute(0, 2, 1)
        x = self.output_layer(x)
        if self.output_dim == 1:
            x = x.squeeze(-1)
        return x
