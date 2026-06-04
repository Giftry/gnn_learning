import torch
import pandas as pd
import os


# ==================== 数据加载 ====================

def load_data(data_dir, num_nodes=228):
    """
    加载PeMSD7数据集
    Args:
        data_dir: 数据目录路径
        num_nodes: 节点数量 (228 或 1026)
    Returns:
        traffic_data: 交通流量数据 DataFrame [time_steps, num_nodes]
        adj_matrix: 邻接矩阵 DataFrame [num_nodes, num_nodes]
    """
    v_file = os.path.join(data_dir, f"PeMSD7_V_{num_nodes}.csv")
    w_file = os.path.join(data_dir, f"PeMSD7_W_{num_nodes}.csv")

    if not os.path.exists(v_file) or not os.path.exists(w_file):
        raise FileNotFoundError(f"数据文件不存在: {v_file} 或 {w_file}")

    traffic_data = pd.read_csv(v_file, header=None)
    adj_matrix = pd.read_csv(w_file, header=None)
    return traffic_data, adj_matrix


# ==================== 数据转换 ====================

def to_tensor(data):
    """
    将 DataFrame 或 numpy 数组转换为 tensor
    Args:
        data: DataFrame 或 ndarray
    Returns:
        tensor: torch.Tensor
    """
    if isinstance(data, pd.DataFrame):
        return torch.tensor(data.values, dtype=torch.float)
    return torch.tensor(data, dtype=torch.float)


def transpose_if_needed(data, adj_matrix):
    """
    如果数据列数与邻接矩阵大小不匹配，转置数据
    Args:
        data: [time_steps, num_nodes] 或 [num_nodes, time_steps]
        adj_matrix: [num_nodes, num_nodes]
    Returns:
        data: [time_steps, num_nodes] (统一格式)
    """
    if data.shape[1] != adj_matrix.shape[0]:
        return data.T
    return data


# ==================== 数据归一化 ====================

def normalize_data(data, mean=None, std=None):
    """
    Z-score 标准化数据
    Args:
        data: 原始数据 tensor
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


def normalize_adjacency_matrix(adj_matrix):
    """
    对称归一化邻接矩阵 A_norm = D^(-1/2) * (A+I) * D^(-1/2)
    Args:
        adj_matrix: 邻接矩阵 DataFrame 或 ndarray
    Returns:
        normalized_adj: 归一化后的邻接矩阵
    """
    adj = to_tensor(adj_matrix)
    adj = adj + torch.eye(adj.size(0))
    rowsum = adj.sum(1)
    d_inv_sqrt = torch.rsqrt(rowsum)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    normalized_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    return normalized_adj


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


# ==================== 数据划分 ====================

def split_data(data, train_ratio=0.8):
    """
    划分训练集和测试集
    Args:
        data: 完整数据集
        train_ratio: 训练集比例
    Returns:
        train_data: 训练数据
        test_data: 测试数据
    """
    split_idx = int(train_ratio * len(data))
    return data[:split_idx], data[split_idx:]


# ==================== 序列构建 ====================

def create_sequences(data, seq_length=20, pred_length=1):
    """
    创建时间序列样本
    Args:
        data: [data_len, num_nodes]
        seq_length: 历史序列长度
        pred_length: 预测长度
    Returns:
        sequences: [num_samples, seq_length + pred_length, num_nodes, 1]
    """
    sequences = []
    for i in range(len(data) - seq_length - pred_length + 1):
        seq = data[i: i + seq_length + pred_length]
        sequences.append(seq)
    sequences = torch.stack(sequences)
    sequences = sequences.unsqueeze(-1)  # 添加特征维度
    return sequences


# ==================== DataLoader ====================

def create_dataloader(data, batch_size=32, shuffle=False):
    """
    创建 PyTorch DataLoader
    Args:
        data: tensor 或 TensorDataset
        batch_size: 批次大小
        shuffle: 是否打乱数据
    Returns:
        DataLoader 对象
    """
    if not isinstance(data, torch.utils.data.TensorDataset):
        dataset = torch.utils.data.TensorDataset(data)
    else:
        dataset = data
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ==================== 一站式数据准备 ====================

def prepare_data(data, adj_matrix, train_ratio=0.8, seq_length=20, pred_length=1, 
                 k_hop=1, batch_size=32):
    """
    一站式数据准备：加载、转换、归一化、划分、构建序列、创建DataLoader

    Args:
        data: 原始交通数据 DataFrame [time_steps, num_nodes]
        adj_matrix: 邻接矩阵
        train_ratio: 训练集比例
        seq_length: 历史序列长度
        pred_length: 预测长度
        k_hop: 邻接矩阵跳数（用于多跳信息聚合）
        batch_size: 批次大小

    Returns:
        train_loader: 训练 DataLoader
        test_loader: 测试 DataLoader
        adj_normalized: 归一化邻接矩阵
        norm_stats: 归一化参数 {"mean": mean, "std": std}
    """
    # 1. 转换数据
    traffic_data = to_tensor(data)
    traffic_data = transpose_if_needed(traffic_data, adj_matrix)

    # 2. 划分数据
    train_data, test_data = split_data(traffic_data, train_ratio)
    print(f"训练集大小: {len(train_data)}, 测试集大小: {len(test_data)}")

    # 3. 归一化（使用训练集统计量）
    mean = train_data.mean()
    std = train_data.std()
    train_data_norm, _, _ = normalize_data(train_data, mean, std)
    test_data_norm, _, _ = normalize_data(test_data, mean, std)
    print(f"归一化参数: mean={mean:.4f}, std={std:.4f}")
    norm_stats = {"mean": mean, "std": std}

    # 4. 归一化邻接矩阵
    adj_normalized = normalize_adjacency_matrix(adj_matrix)
    if k_hop > 1:
        adj_normalized = compute_k_hop_adjacency(adj_normalized, k=k_hop)
        print(f"使用 {k_hop} 跳邻接矩阵")

    # 5. 构建序列
    train_seqs = create_sequences(train_data_norm, seq_length=seq_length, pred_length=pred_length)
    test_seqs = create_sequences(test_data_norm, seq_length=seq_length, pred_length=pred_length)
    print(f"训练序列形状: {train_seqs.shape}")
    print(f"测试序列形状: {test_seqs.shape}")

    # 6. 创建 DataLoader
    train_loader = create_dataloader(train_seqs, batch_size=batch_size)
    test_loader = create_dataloader(test_seqs, batch_size=batch_size)

    return train_loader, test_loader, adj_normalized, norm_stats


# ==================== 兼容性别名 ====================

def split_and_prepare_data(data, adj_matrix, train_ratio=0.8, seq_length=20, pred_length=1, 
                           k_hop=1, batch_size=32):
    """
    split_and_prepare_data 是 prepare_data 的别名，保持向后兼容
    """
    return prepare_data(data, adj_matrix, train_ratio, seq_length, pred_length, k_hop, batch_size)
