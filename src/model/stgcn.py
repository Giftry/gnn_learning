import torch
import torch.nn as nn

from .gcn import GraphConvolution, ResidualGraphConvolution


class Temporal_Conv(nn.Module):
    """时间卷积：在时间维度上做1D卷积"""
    def __init__(self, input_dim, output_dim, kernel_size=3, dropout=0.1):
        super(Temporal_Conv, self).__init__()
        self.conv = nn.Conv2d(
            in_channels=input_dim,
            out_channels=output_dim,
            kernel_size=(kernel_size, 1),
            padding=(0, 0)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = torch.relu(x)
        x = self.dropout(x)
        return x


class Spatial_Graph_Conv(nn.Module):
    """简单图卷积：H' = A_norm @ H @ W"""
    def __init__(self, c_in, c_out):
        super(Spatial_Graph_Conv, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.fc = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x, adj):
        batch_size, c_in, time_steps, num_nodes = x.shape
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size * time_steps, num_nodes, c_in)
        x = torch.matmul(adj, x)
        x = torch.matmul(x, self.fc.weight)
        x = x.reshape(batch_size, time_steps, num_nodes, self.c_out)
        x = x.permute(0, 3, 1, 2)
        return x


class STGCNBlock(nn.Module):
    """STGCN 块：时间卷积 + 空间图卷积 + 残差连接"""

    def __init__(self, in_channels, out_channels, num_nodes, Kt=3, dropout=0.1):
        super(STGCNBlock, self).__init__()
        self.temporal_conv1 = Temporal_Conv(in_channels, out_channels, Kt, dropout)
        self.spatial_conv = Spatial_Graph_Conv(out_channels, out_channels)
        self.temporal_conv2 = Temporal_Conv(out_channels, out_channels, Kt, dropout)
        self.layer_norm = nn.LayerNorm([out_channels, num_nodes])
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)) if in_channels != out_channels else None

    def forward(self, x, adj):
        residual = x
        x = self.temporal_conv1(x)
        x = self.spatial_conv(x, adj)
        x = self.temporal_conv2(x)
        if self.residual is not None:
            residual = self.residual(residual)
        if residual.size(2) != x.size(2):
            time_diff = residual.size(2) - x.size(2)
            start = time_diff // 2
            end = start + x.size(2)
            residual = residual[:, :, start:end, :]
        x = x + residual
        x = self.layer_norm(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        x = self.dropout(x)
        return x


class STGCN(nn.Module):
    """时空图卷积网络 (STGCN)"""

    def __init__(self, num_nodes, input_dim, hidden_dim, output_dim, Kt=3, dropout=0.1):
        super(STGCN, self).__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        self.Kt = Kt

        self.st_conv = STGCNBlock(
            in_channels=input_dim,
            out_channels=hidden_dim,
            num_nodes=num_nodes,
            Kt=Kt,
            dropout=dropout
        )

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, adj):
        x = x.permute(0, 3, 1, 2)
        x = self.st_conv(x, adj)
        x = x[:, :, -1, :]
        x = x.permute(0, 2, 1)
        x = self.output_layer(x)
        if self.output_dim == 1:
            x = x.squeeze(-1)
        return x


class TemporalConvLayer(nn.Module):
    """兼容旧的时间卷积层接口"""

    def __init__(self, input_dim, output_dim, kernel_size=3, stride=1, padding=1, dropout=0.1):
        super(TemporalConvLayer, self).__init__()
        self.conv = nn.Conv2d(input_dim, output_dim, (kernel_size, 1),
                              stride=(stride, 1), padding=(padding, 0))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm2d(output_dim)

    def forward(self, x):
        x = x.transpose(1, 3)
        x = self.conv(x)
        x = self.norm(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = x.transpose(1, 3)
        return x
