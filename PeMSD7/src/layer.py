import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """图卷积层"""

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
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            output += self.bias
        return output


class GraphAttentionLayer(nn.Module):
    """图注意力层 (GAT)"""

    def __init__(self, input_dim, output_dim, dropout=0.6, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Parameter(torch.randn(input_dim, output_dim))
        self.a = nn.Parameter(torch.randn(2 * output_dim, 1))

        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)

    def forward(self, x, adj):
        h = torch.matmul(x, self.W)
        N = h.size(1)

        a_input = torch.cat([h.repeat(1, 1, N).view(-1, N * N, h.size(-1)),
                             h.repeat(1, N, 1)], dim=-1).view(-1, N, N, 2 * h.size(-1))
        e = self.leaky_relu(torch.matmul(a_input, self.a).squeeze(-1))

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        attention = F.dropout(attention, self.dropout, training=self.training)

        h_prime = torch.matmul(attention, h)
        return h_prime


class ResidualGraphConvolution(nn.Module):
    """带残差连接的图卷积层"""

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


class TemporalConvLayer(nn.Module):
    """时间卷积层"""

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
        x = F.relu(x)
        x = self.dropout(x)
        x = x.transpose(1, 3)
        return x


class SpatialTemporalAttention(nn.Module):
    """时空注意力机制"""

    def __init__(self, input_dim, num_nodes):
        super(SpatialTemporalAttention, self).__init__()
        self.input_dim = input_dim
        self.num_nodes = num_nodes

        self.W_s = nn.Parameter(torch.randn(input_dim, input_dim))
        self.W_t = nn.Parameter(torch.randn(input_dim, input_dim))
        self.W_att = nn.Parameter(torch.randn(2 * input_dim, 1))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_s)
        nn.init.xavier_uniform_(self.W_t)
        nn.init.xavier_uniform_(self.W_att)

    def forward(self, x):
        batch_size, seq_len, num_nodes, feat_dim = x.shape

        x_s = torch.matmul(x, self.W_s)
        x_t = torch.matmul(x, self.W_t)

        x_s = x_s.unsqueeze(2).repeat(1, 1, num_nodes, 1, 1)
        x_t = x_t.unsqueeze(1).repeat(1, num_nodes, 1, 1, 1)

        concat = torch.cat([x_s, x_t], dim=-1)
        e = torch.matmul(concat, self.W_att).squeeze(-1)
        att = F.softmax(e, dim=-1)

        x_att = torch.matmul(att, x)
        return x_att


class GatedTemporalConv(nn.Module):
    """门控时间卷积层"""

    def __init__(self, input_dim, output_dim, kernel_size=3, dropout=0.1):
        super(GatedTemporalConv, self).__init__()
        self.conv = nn.Conv1d(input_dim, 2 * output_dim, kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.transpose(1, 2)
        conv_out = self.conv(x)
        conv_out = conv_out.transpose(1, 2)

        out, gate = conv_out.chunk(2, dim=-1)
        out = out * torch.sigmoid(gate)
        out = self.dropout(out)
        return out