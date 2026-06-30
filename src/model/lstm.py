import torch
import torch.nn as nn


class LSTM(nn.Module):
    """LSTM 基线模型 - 用于时空预测"""
    def __init__(self, num_nodes, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.1):
        super(LSTM, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM 接收每个节点的时间序列
        # 输入: [batch, seq_len, input_dim] (每个节点独立)
        # 输出: [batch, output_dim]
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj=None):
        # x: [batch, seq_len, nodes, feat]
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        # 对每个节点分别处理
        # [batch, seq_len, nodes, feat] -> [batch*nodes, seq_len, feat]
        x = x.transpose(1, 2)  # [batch, nodes, seq_len, feat]
        x = x.reshape(batch_size * num_nodes, seq_len, feat_dim)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 取最后一个时间步的隐状态
        # h_n: [num_layers, batch*nodes, hidden_dim]
        last_hidden = h_n[-1]  # [batch*nodes, hidden_dim]
        
        # 全连接层
        out = self.fc(last_hidden)  # [batch*nodes, output_dim]
        out = self.dropout(out)
        
        # 恢复形状: [batch*nodes, output_dim] -> [batch, nodes, output_dim]
        out = out.reshape(batch_size, num_nodes, -1)
        
        return out
