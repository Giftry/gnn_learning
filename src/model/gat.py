import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """QKV-based 图注意力层"""

    def __init__(self, input_dim, output_dim, dropout=0.6, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.alpha = alpha
        
        self.W_q = nn.Parameter(torch.randn(input_dim, output_dim))
        self.W_k = nn.Parameter(torch.randn(input_dim, output_dim))
        self.W_v = nn.Parameter(torch.randn(input_dim, output_dim))
        self.W_o = nn.Parameter(torch.randn(output_dim, output_dim))
        
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, x, adj):
        """
        Args:
            x: [batch, ..., num_nodes, feat_dim]
            adj: [num_nodes, num_nodes] - 邻接矩阵
        Returns:
            out: [batch, ..., num_nodes, output_dim]
        """
        original_shape = x.shape
        num_nodes = x.size(-2)
        feat_dim = x.size(-1)
        
        x_flat = x.reshape(-1, num_nodes, feat_dim)
        batch_size_flat = x_flat.size(0)
        
        Q = torch.matmul(x_flat, self.W_q)
        K = torch.matmul(x_flat, self.W_k)
        V = torch.matmul(x_flat, self.W_v)
        
        d_k = Q.size(-1)
        attention_scores = torch.matmul(Q, K.transpose(1, 2)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        
        if adj is not None:
            adj_expanded = adj.unsqueeze(0).repeat(batch_size_flat, 1, 1)
            mask = adj_expanded > 0
            attention_scores = attention_scores.masked_fill(~mask, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = F.dropout(attention_weights, self.dropout, training=self.training)
        
        out = torch.matmul(attention_weights, V)
        out = torch.matmul(out, self.W_o)
        
        out = out.reshape(original_shape[:-2] + (num_nodes, -1))
        return out


class GAT(nn.Module):
    """图注意力网络 - 使用 QKV-based 注意力机制"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.2, alpha=0.2, n_heads=4):
        super(GAT, self).__init__()
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.n_heads = n_heads
        
        if len(hidden_dims) == 1:
            h0, h1 = hidden_dims[0], hidden_dims[0]
        else:
            h0, h1 = hidden_dims[0], hidden_dims[1]
        
        self.gat1 = nn.ModuleList([
            GraphAttentionLayer(input_dim, h0 // n_heads, dropout=dropout, alpha=alpha)
            for _ in range(n_heads)
        ])
        
        self.gat2 = nn.ModuleList([
            GraphAttentionLayer(h0, h1 // n_heads, dropout=dropout, alpha=alpha)
            for _ in range(n_heads)
        ])
        
        self.out_att = GraphAttentionLayer(h1, output_dim, dropout=dropout, alpha=alpha)

    def forward(self, x, adj):
        """
        Args:
            x: [batch, n_his, num_nodes, feat_dim]
            adj: [num_nodes, num_nodes]
        Returns:
            output: [batch, num_nodes]
        """
        head_outputs = []
        for att in self.gat1:
            head_outputs.append(att(x, adj))
        h = torch.cat(head_outputs, dim=-1)
        h = F.elu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        
        head_outputs = []
        for att in self.gat2:
            head_outputs.append(att(h, adj))
        h = torch.cat(head_outputs, dim=-1)
        h = F.elu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        
        h = self.out_att(h, adj)
        h = h[:, -1, :, :]
        return h.squeeze(-1)
