import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layer import GraphConvolution


class TGCNCell(nn.Module):
    """TGCN单元 - 结合LSTM和图卷积"""

    def __init__(self, input_dim, hidden_dim, num_nodes):
        super(TGCNCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        
        # 输入门
        self.gate1_i = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.gate2_i = nn.Linear(hidden_dim, hidden_dim)
        
        # 遗忘门
        self.gate1_f = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.gate2_f = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出门
        self.gate1_o = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.gate2_o = nn.Linear(hidden_dim, hidden_dim)
        
        # 候选细胞
        self.gate1_c = GraphConvolution(input_dim + hidden_dim, hidden_dim)
        self.gate2_c = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, adj, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=-1)
        
        i = torch.sigmoid(self.gate1_i(combined, adj) + self.gate2_i(h_prev))
        f = torch.sigmoid(self.gate1_f(combined, adj) + self.gate2_f(h_prev))
        o = torch.sigmoid(self.gate1_o(combined, adj) + self.gate2_o(h_prev))
        c_candidate = torch.tanh(self.gate1_c(combined, adj) + self.gate2_c(h_prev))
        
        c_new = f * c_prev + i * c_candidate
        h_new = o * torch.tanh(c_new)
        
        return h_new, c_new


class TGCN(nn.Module):
    """时间图卷积网络 - LSTM+GCN结构"""

    def __init__(self, num_nodes, input_dim, hidden_dims, output_dim, dropout=0.1):
        super(TGCN, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dims[0]
        
        self.tgcn_cell = TGCNCell(input_dim, hidden_dims[0], num_nodes)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc2 = nn.Linear(hidden_dims[1], output_dim)

    def forward(self, x, adj):
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        # 初始化隐藏状态
        h = torch.zeros(batch_size, num_nodes, self.hidden_dim, device=x.device)
        c = torch.zeros(batch_size, num_nodes, self.hidden_dim, device=x.device)
        
        # 序列处理
        for t in range(seq_len):
            x_t = x[:, t, :, :]  # [batch, nodes, feat]
            h, c = self.tgcn_cell(x_t, adj, h, c)
        
        # 输出预测
        h = self.dropout(h)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        output = self.fc2(h)
        
        return output
