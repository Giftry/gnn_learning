
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from .model import GCN
from .data_utils import denormalize_data


def train_traffic_gcn_custom(
    train_seqs,
    train_targets,
    adj_normalized,
    num_nodes,
    epochs=100,
    learning_rate=0.005,
    batch_size=32,
    hidden_dims=[128, 64, 32],
    dropout=0.1,
):
    """
    训练 GCN 模型（接收已经构建好的训练数据）

    Args:
        train_seqs: 训练序列 [train_samples, seq_length, num_nodes]
        train_targets: 训练目标 [train_samples, pred_length, num_nodes]
        adj_normalized: 归一化邻接矩阵
        num_nodes: 节点数量
        epochs: 训练轮数
        learning_rate: 学习率
        batch_size: 批次大小
        hidden_dims: 隐藏层维度列表
        dropout: dropout比例

    Returns:
        model: 训练好的模型
        losses: 训练损失曲线
    """
    train_seqs = train_seqs.transpose(1, 2)
    train_targets = train_targets.squeeze(1)

    print(f"训练集样本数: {train_seqs.shape[0]}")
    print(f"训练集形状:   sequences={train_seqs.shape}, targets={train_targets.shape}")

    model = GCN(
        num_nodes=num_nodes,
        input_dim=train_seqs.shape[2],
        hidden_dims=hidden_dims,
        output_dim=1,
        dropout=dropout,
    )

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    dataset = torch.utils.data.TensorDataset(train_seqs, train_targets)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    losses = []
    print("开始训练GCN模型...")

    for epoch in range(epochs):
        epoch_loss, batch_count = 0.0, 0

        for batch_seq, batch_targets in dataloader:
            optimizer.zero_grad()
            output = model(batch_seq, adj_normalized).squeeze(-1)
            loss = criterion(output, batch_targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1

        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        losses.append(avg_loss)

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d}, Loss: {avg_loss:.6f}")

    print("训练完成!")
    return model, losses


def evaluate_on_test(model, test_seqs, adj_normalized, model_type="gcn", seq_length=20, norm_stats=None, batch_size=32):
    """
    在测试集上评估模型（接收已经构建好的测试数据）

    Args:
        model: 训练好的模型
        test_seqs: 测试序列 [test_samples, seq_length + pred_length, num_nodes, 1]
        adj_normalized: 归一化邻接矩阵
        model_type: 模型类型
        seq_length: 历史序列长度
        norm_stats: 归一化参数 {"mean": mean, "std": std}
        batch_size: 批次大小

    Returns:
        predictions: [test_samples, num_nodes] 预测值（原始尺度）
        targets:     [test_samples, num_nodes] 真实值（原始尺度）
    """
    model.eval()
    
    print(f"\n测试集样本数: {test_seqs.shape[0]}")
    print(f"测试集形状:   sequences={test_seqs.shape}")

    test_dataset = torch.utils.data.TensorDataset(test_seqs)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_seq, in test_loader:
            # 分离输入和标签
            batch_x = batch_seq[:, :seq_length, :, :]
            batch_y = batch_seq[:, seq_length:, :, :].squeeze(-1).squeeze(1)
            
            # 根据模型类型处理输入
            if model_type in ["gcn", "resgcn", "gat"]:
                # 纯图模型：需要调整维度为 [batch, nodes, seq_len]
                batch_x = batch_x.transpose(1, 2).squeeze(-1)
                
            output = model(batch_x, adj_normalized).squeeze(-1)
            all_preds.append(output)
            all_targets.append(batch_y)

    predictions = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    # 反归一化到原始尺度
    if norm_stats is not None:
        mean = norm_stats["mean"]
        std = norm_stats["std"]
        predictions = denormalize_data(predictions, mean, std)
        targets = denormalize_data(targets, mean, std)

    return predictions, targets


def compute_metrics(predictions, targets):
    """计算评估指标"""
    pred_np = predictions.numpy()
    true_np = targets.numpy()

    mae = np.mean(np.abs(pred_np - true_np))
    rmse = np.sqrt(np.mean((pred_np - true_np) ** 2))
    epsilon = 1e-8
    mape = np.mean(np.abs((true_np - pred_np) / (true_np + epsilon))) * 100

    ss_res = np.sum((true_np - pred_np) ** 2)
    ss_tot = np.sum((true_np - np.mean(true_np)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + epsilon))

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "R²": r2}

    print("\n" + "=" * 40)
    print("📊 测试集评估结果")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    print("=" * 40)

    return metrics
