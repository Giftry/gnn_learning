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


def weight_matrix_from_distance(adj_matrix, sigma2=0.1, epsilon=0.5, scaling=True):
    """
    距离矩阵 → 权重矩阵（对齐 STGCN 论文实现）
    
    参考论文 Eq.10: W = exp(-W²/σ²) * mask
    步骤:
      1) 距离值除以 10000 做数值缩放
      2) 高斯核变换: exp(-d²/2σ²)
      3) epsilon 阈值稀疏化: 小于 epsilon 的边设为0
      4) 对角线清零: 不加自环（切比雪夫多项式的 T₀ 项相当于自环）
    
    Args:
        adj_matrix: 距离矩阵 DataFrame 或 ndarray
        sigma2: 高斯核的 sigma² 参数，默认 0.1
        epsilon: 稀疏化阈值，默认 0.5
        scaling: 是否做数值缩放，默认 True
    
    Returns:
        W: 权重矩阵 tensor [num_nodes, num_nodes]，对角线为0
    """
    adj = to_tensor(adj_matrix)
    num_nodes = adj.size(0)
    
    # 判断是否是 0/1 二值矩阵
    unique_vals = torch.unique(adj)
    is_binary = len(unique_vals) <= 2 and set(unique_vals.tolist()).issubset({0, 1})
    
    if is_binary or not scaling:
        # 二值矩阵或不需要缩放：直接返回，对角线清零
        mask = torch.eye(num_nodes, device=adj.device)
        return adj * (1 - mask)
    
    # 距离矩阵处理（对齐论文）
    # 步骤1: 数值缩放，除以 10000
    W = adj / 10000.0
    
    # 步骤2: 高斯核变换 exp(-W²/σ²)
    W2 = W * W
    gaussian_weights = torch.exp(-W2 / sigma2)
    
    # 步骤3: epsilon 阈值稀疏化
    sparse_mask = (gaussian_weights >= epsilon).float()
    
    # 步骤4: 对角线清零（不加自环）
    diag_mask = 1 - torch.eye(num_nodes, device=adj.device)
    
    W = gaussian_weights * sparse_mask * diag_mask
    
    return W


def normalize_adjacency_matrix(adj_matrix):
    """
    对称归一化邻接矩阵 A_norm = D^(-1/2) * (A+I) * D^(-1/2)
    
    处理流程（对齐论文）:
      1) 距离矩阵 → 权重矩阵（高斯核 + epsilon稀疏化 + 对角线清零）
      2) 添加自环 I（标准GCN做法，一阶近似需要）
      3) 对称归一化
    
    Args:
        adj_matrix: 邻接矩阵 DataFrame 或 ndarray（可以是距离矩阵或二值矩阵）
    Returns:
        normalized_adj: 归一化后的邻接矩阵
    """
    adj = to_tensor(adj_matrix)
    num_nodes = adj.size(0)
    
    # 判断矩阵类型：是二值 0/1 矩阵还是距离/权重矩阵
    max_val = adj.max().item()
    is_distance_matrix = max_val > 10  # 值大于10说明是距离矩阵
    
    if is_distance_matrix:
        # 距离矩阵 → 权重矩阵（对齐论文）
        W = weight_matrix_from_distance(adj)
        # 添加自环（标准 GCN 做法）
        adj_with_self_loop = W + torch.eye(num_nodes, device=adj.device)
    else:
        # 二值 0/1 邻接矩阵：直接加自环
        adj_with_self_loop = adj + torch.eye(num_nodes, device=adj.device)
    
    # 计算度矩阵：基于已添加自环的矩阵
    rowsum = adj_with_self_loop.sum(1)
    d_inv_sqrt = torch.rsqrt(rowsum)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    
    # 对称归一化：A_norm = D^(-1/2) * (A+I) * D^(-1/2)
    normalized_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj_with_self_loop), d_mat_inv_sqrt)
    
    return normalized_adj


# ==================== 数据划分 ====================

def split_data(data, train_ratio=0.7, val_ratio=0.1):
    """
    划分训练集、验证集和测试集
    Args:
        data: 完整数据集
        train_ratio: 训练集比例
        val_ratio: 验证集比例
    Returns:
        train_data: 训练数据
        val_data: 验证数据
        test_data: 测试数据
    """
    n = len(data)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    return data[:train_end], data[train_end:val_end], data[val_end:]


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

def create_dataloader(data, batch_size=32, shuffle=True):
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

def prepare_data(data, adj_matrix, train_ratio=0.7, val_ratio=0.1, seq_length=20, pred_length=1, 
                 batch_size=32):
    """
    一站式数据准备：加载、转换、归一化、划分、构建序列、创建DataLoader

    Args:
        data: 原始交通数据 DataFrame [time_steps, num_nodes]
        adj_matrix: 邻接矩阵
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seq_length: 历史序列长度
        pred_length: 预测长度
        batch_size: 批次大小

    Returns:
        train_loader: 训练 DataLoader
        val_loader: 验证 DataLoader
        test_loader: 测试 DataLoader
        adj_normalized: 归一化邻接矩阵
        norm_stats: 归一化参数 {"mean": mean, "std": std}
    """
    # 1. 转换数据
    traffic_data = to_tensor(data)
    traffic_data = transpose_if_needed(traffic_data, adj_matrix)

    # 2. 划分数据
    train_data, val_data, test_data = split_data(traffic_data, train_ratio, val_ratio)
    print(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}, 测试集大小: {len(test_data)}")

    # 3. 归一化（使用训练集统计量）
    mean = train_data.mean()
    std = train_data.std()
    train_data_norm, _, _ = normalize_data(train_data, mean, std)
    val_data_norm, _, _ = normalize_data(val_data, mean, std)
    test_data_norm, _, _ = normalize_data(test_data, mean, std)
    print(f"归一化参数: mean={mean:.4f}, std={std:.4f}")
    norm_stats = {"mean": mean, "std": std}

    # 4. 归一化邻接矩阵
    adj_normalized = normalize_adjacency_matrix(adj_matrix)

    # 5. 构建序列
    train_seqs = create_sequences(train_data_norm, seq_length=seq_length, pred_length=pred_length)
    val_seqs = create_sequences(val_data_norm, seq_length=seq_length, pred_length=pred_length)
    test_seqs = create_sequences(test_data_norm, seq_length=seq_length, pred_length=pred_length)
    print(f"训练序列形状: {train_seqs.shape}")
    print(f"验证序列形状: {val_seqs.shape}")
    print(f"测试序列形状: {test_seqs.shape}")

    # 6. 创建 DataLoader
    train_loader = create_dataloader(train_seqs, batch_size=batch_size, shuffle=True)  # 训练集打乱
    val_loader = create_dataloader(val_seqs, batch_size=batch_size, shuffle=False)
    test_loader = create_dataloader(test_seqs, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, adj_normalized, norm_stats


# ==================== 兼容性别名 ====================

def split_and_prepare_data(data, adj_matrix, train_ratio=0.7, val_ratio=0.1, seq_length=20, pred_length=1, 
                           batch_size=32):
    """
    split_and_prepare_data 是 prepare_data 的别名，保持向后兼容
    """
    return prepare_data(data, adj_matrix, train_ratio, val_ratio, seq_length, pred_length, batch_size)


# ==================== STGCN 专用：预计算切比雪夫多项式 ====================

def prepare_data_for_stgcn(data, adj_matrix, train_ratio=0.7, val_ratio=0.1, seq_length=20, pred_length=1, 
                           batch_size=32):
    """
    为 STGCN 准备数据

    Args:
        data: 原始交通数据 DataFrame [time_steps, num_nodes]
        adj_matrix: 邻接矩阵
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seq_length: 历史序列长度 (n_his)
        pred_length: 预测长度
        batch_size: 批次大小

    Returns:
        train_loader: 训练 DataLoader
        val_loader: 验证 DataLoader
        test_loader: 测试 DataLoader
        adj_normalized: 归一化邻接矩阵
        norm_stats: 归一化参数
    """
    # 使用标准数据准备流程
    train_loader, val_loader, test_loader, adj_normalized, norm_stats = prepare_data(
        data, adj_matrix, train_ratio, val_ratio, seq_length, pred_length, batch_size
    )

    return train_loader, val_loader, test_loader, adj_normalized, norm_stats
