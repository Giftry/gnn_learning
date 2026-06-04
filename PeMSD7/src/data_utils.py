import torch
import pandas as pd
import os


def compute_k_hop_adjacency(adj, k=2):
    """
    计算 k 跳邻接矩阵 A^k
    Args:
        adj: 归一化邻接矩阵 [num_nodes, num_nodes]
        k: 跳数
    Returns:
        k_hop_adj: k 跳邻接矩阵
    """
    k_hop_adj = adj
    for _ in range(k - 1):
        k_hop_adj = torch.matmul(k_hop_adj, adj)
    return k_hop_adj


def normalize_adjacency_matrix(adj_matrix):
    """对称归一化邻接矩阵 A_norm = D^(-1/2) * (A+I) * D^(-1/2)"""
    if isinstance(adj_matrix, pd.DataFrame):
        adj = torch.tensor(adj_matrix.values, dtype=torch.float)
    else:
        adj = torch.tensor(adj_matrix, dtype=torch.float)

    adj = adj + torch.eye(adj.size(0))
    rowsum = adj.sum(1)
    d_inv_sqrt = torch.rsqrt(rowsum)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    normalized_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    return normalized_adj


def normalize_data(data, mean=None, std=None):
    """
    Z-score 标准化数据
    Args:
        data: [time_steps, num_nodes] 原始交通数据
        mean: 可选，指定均值
        std: 可选，指定标准差
    Returns:
        normalized_data: 归一化后的数据
        mean: 计算得到的均值
        std: 计算得到的标准差
    """
    if mean is None or std is None:
        mean = data.mean()
        std = data.std()
    
    normalized_data = (data - mean) / (std + 1e-8)
    return normalized_data, mean, std


def denormalize_data(data, mean, std):
    """
    反归一化数据
    Args:
        data: 归一化后的数据
        mean: 归一化时使用的均值
        std: 归一化时使用的标准差
    Returns:
        original_data: 恢复原始尺度的数据
    """
    return data * (std + 1e-8) + mean


def prepare_traffic_data(mid_data, mid_matrix, train_data=None):
    """
    准备交通数据，支持归一化
    
    Args:
        mid_data: 全部交通数据或仅测试数据
        mid_matrix: 邻接矩阵
        train_data: 训练数据，用于计算归一化参数（如果为None则基于mid_data计算）
    Returns:
        traffic_data: 归一化后的交通数据
        adj_normalized: 归一化邻接矩阵
        norm_stats: 归一化参数 (mean, std)
    """
    adj_normalized = normalize_adjacency_matrix(mid_matrix)

    if isinstance(mid_data, pd.DataFrame):
        traffic_data = torch.tensor(mid_data.values, dtype=torch.float)
    else:
        traffic_data = torch.tensor(mid_data, dtype=torch.float)

    if traffic_data.shape[1] != adj_normalized.shape[0]:
        traffic_data = traffic_data.T

    # 归一化
    if train_data is not None:
        # 使用训练数据计算归一化参数
        traffic_data, mean, std = normalize_data(traffic_data, train_data.mean(), train_data.std())
    else:
        traffic_data, mean, std = normalize_data(traffic_data)
    
    norm_stats = {"mean": mean, "std": std}
    
    print(f"Data shape: {traffic_data.shape}, Adj shape: {adj_normalized.shape}")
    print(f"归一化参数: mean={mean:.4f}, std={std:.4f}")
    return traffic_data, adj_normalized, norm_stats


def create_sequences(data, seq_length=20, pred_length=1):
    """
    创建时间序列样本（4D格式，输入包含历史时间步和目标时间步）
    Args:
        data: [data_len, num_nodes]
    Returns:
        sequences: [num_samples, seq_length + pred_length, num_nodes, 1]
                   包含 n_his 个历史时间步和 pred_length 个目标时间步
    """
    sequences = []
    for i in range(len(data) - seq_length - pred_length + 1):
        # 包含历史时间步 + 目标时间步
        seq = data[i: i + seq_length + pred_length]
        sequences.append(seq)
    sequences = torch.stack(sequences)
    
    # 添加特征维度
    sequences = sequences.unsqueeze(-1)
    
    return sequences


def split_and_prepare_data(data, adj_matrix, train_ratio=0.8, seq_length=20, pred_length=1, k_hop=1):
    """
    先划分训练集和测试集，再分别构建时间序列

    Args:
        data: 原始交通数据 DataFrame [time_steps, num_nodes]
        adj_matrix: 邻接矩阵
        train_ratio: 训练集比例
        seq_length: 历史序列长度
        pred_length: 预测长度
        k_hop: 邻接矩阵的跳数，用于多跳信息聚合

    Returns:
        train_seqs: 训练序列 [train_samples, seq_length + pred_length, num_nodes, 1]
        test_seqs: 测试序列 [test_samples, seq_length + pred_length, num_nodes, 1]
        adj_normalized: 归一化邻接矩阵（可能是 k 跳版本）
        norm_stats: 归一化参数 (mean, std)
    """
    # 先转换为 tensor 并划分
    if isinstance(data, pd.DataFrame):
        traffic_data = torch.tensor(data.values, dtype=torch.float)
    else:
        traffic_data = torch.tensor(data, dtype=torch.float)
    
    if traffic_data.shape[1] != adj_matrix.shape[0]:
        traffic_data = traffic_data.T
    
    split_idx = int(train_ratio * len(traffic_data))
    
    train_data = traffic_data[:split_idx]
    test_data = traffic_data[split_idx:]
    
    print(f"训练集大小: {len(train_data)}, 测试集大小: {len(test_data)}")
    
    # 使用训练集计算归一化参数
    mean = train_data.mean()
    std = train_data.std()
    
    # 归一化
    train_data_norm, _, _ = normalize_data(train_data, mean, std)
    test_data_norm, _, _ = normalize_data(test_data, mean, std)
    
    print(f"归一化参数: mean={mean:.4f}, std={std:.4f}")
    
    # 归一化邻接矩阵
    adj_normalized = normalize_adjacency_matrix(adj_matrix)
    
    # 计算多跳邻接矩阵
    if k_hop > 1:
        adj_normalized = compute_k_hop_adjacency(adj_normalized, k=k_hop)
    
    # 创建序列
    train_seqs = create_sequences(train_data_norm, seq_length=seq_length, pred_length=pred_length)
    test_seqs = create_sequences(test_data_norm, seq_length=seq_length, pred_length=pred_length)

    print(f"训练序列形状: {train_seqs.shape}")
    print(f"测试序列形状: {test_seqs.shape}")
    
    norm_stats = {"mean": mean, "std": std}

    return train_seqs, test_seqs, adj_normalized, norm_stats


def load_data(data_dir, num_nodes=228):
    """
    加载PeMSD7数据集
    Args:
        data_dir: 数据目录路径
        num_nodes: 节点数量 (228 或 1026)
    Returns:
        mid_data: 交通流量数据
        mid_matrix: 邻接矩阵
    """
    v_file = os.path.join(data_dir, f"PeMSD7_V_{num_nodes}.csv")
    w_file = os.path.join(data_dir, f"PeMSD7_W_{num_nodes}.csv")

    if not os.path.exists(v_file) or not os.path.exists(w_file):
        raise FileNotFoundError(f"数据文件不存在: {v_file} 或 {w_file}")

    mid_data = pd.read_csv(v_file, header=None)
    mid_matrix = pd.read_csv(w_file, header=None)
    return mid_data, mid_matrix