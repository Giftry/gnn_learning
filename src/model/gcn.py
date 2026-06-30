import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_dim))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        output = torch.matmul(adj, x)
        output = torch.matmul(output, self.weight)
        if self.bias is not None:
            output += self.bias
        return output


class ResidualGraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True, dropout=0.1):
        super(ResidualGraphConvolution, self).__init__()
        self.gc = GraphConvolution(input_dim, output_dim, bias)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)
        self.residual = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None

    def forward(self, x, adj):
        out = self.gc(x, adj)
        out = F.relu(out)
        out = self.dropout(out)
        if self.residual is not None:
            residual = self.residual(x)
        else:
            residual = x
        out = self.norm(out + residual)
        return out


class GCN(nn.Module):
    """图卷积神经网络 - 纯空间图卷积，对每个时间步单独聚合"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.2):
        """
        Args:
            num_nodes: 节点数量
            input_dim: 输入维度 = n_his (历史时间步长)
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度 = n_pre (预测时间步长)
            dropout: Dropout比率
        """
        super(GCN, self).__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim  # 历史时间步长 = n_his (历史时间步长)
        self.output_dim = output_dim  # 预测时间步长
        
        # 图卷积层
        layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(layer_dims) - 1):
            layers.append(GraphConvolution(layer_dims[i], layer_dims[i + 1]))
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm([num_nodes, output_dim])

    def forward(self, x, adj):
        """
        Args:
            x: 输入张量，形状为 [batch, n_his, num_nodes, feat_dim]
               - n_his: 历史时间步长
               - feat_dim: 每个时间步的特征维度 (通常为1)
            adj: 邻接矩阵，形状为 [num_nodes, num_nodes]
        
        Returns:
            output: 输出张量
               - 如果 n_pre=1: [batch, num_nodes]
               - 如果 n_pre>1: [batch, num_nodes, n_pre]
        """
        batch_size = x.size(0)
        
        # 形状转换：合并时间维度和特征维度作为GCN的输入特征
        # [batch, n_his, num_nodes, feat_dim] -> [batch, num_nodes, n_his * feat_dim]
        x = x.permute(0, 2, 1, 3)  # [batch, num_nodes, n_his, feat_dim]
        x = x.reshape(batch_size, self.num_nodes, -1)  # [batch, num_nodes, n_his * feat_dim]
        
        # 图卷积前向传播
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
        
        # 应用层归一化
        h = self.layer_norm(h)
        
        # 根据预测步长返回对应形状
        if self.output_dim == 1:
            return h.squeeze(-1)  # [batch, num_nodes]
        return h  # [batch, num_nodes, n_pre]


class ResGCN(nn.Module):
    """带残差连接的图卷积神经网络 - 纯空间图卷积"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        """
        Args:
            num_nodes: 节点数量
            input_dim: 输入维度 = n_his (历史时间步长)
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度 = n_pre (预测时间步长)
            dropout: Dropout比率
        """
        super(ResGCN, self).__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim  # 预测时间步长
        
        # 残差图卷积层
        layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(layer_dims) - 1):
            layers.append(ResidualGraphConvolution(layer_dims[i], layer_dims[i + 1], dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        """
        Args:
            x: 输入张量，形状为 [batch, n_his, num_nodes, feat_dim]
               - n_his: 历史时间步长
               - feat_dim: 每个时间步的特征维度 (通常为1)
            adj: 邻接矩阵，形状为 [num_nodes, num_nodes]
        
        Returns:
            output: 输出张量
               - 如果 n_pre=1: [batch, num_nodes]
               - 如果 n_pre>1: [batch, num_nodes, n_pre]
        """
        batch_size = x.size(0)
        
        # 形状转换：合并时间维度和特征维度作为GCN的输入特征
        # [batch, n_his, num_nodes, feat_dim] -> [batch, num_nodes, n_his * feat_dim]
        x = x.permute(0, 2, 1, 3)  # [batch, num_nodes, n_his, feat_dim]
        x = x.reshape(batch_size, self.num_nodes, -1)  # [batch, num_nodes, n_his * feat_dim]
        
        # 残差图卷积前向传播
        h = x
        for layer in self.layers:
            h = layer(h, adj)
        
        # 根据预测步长返回对应形状
        if self.output_dim == 1:
            return h.squeeze(-1)  # [batch, num_nodes]
        return h  # [batch, num_nodes, n_pre]
