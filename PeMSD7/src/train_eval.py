import torch
import numpy as np
from .data_utils import denormalize_data


def evaluate_on_test(model, test_loader, adj_normalized, model_type="gcn", seq_length=20, norm_stats=None):
    """
    在测试集上评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试 DataLoader
        adj_normalized: 归一化邻接矩阵
        model_type: 模型类型
        seq_length: 历史序列长度
        norm_stats: 归一化参数 {"mean": mean, "std": std}

    Returns:
        predictions: [test_samples, num_nodes] 预测值（原始尺度）
        targets:     [test_samples, num_nodes] 真实值（原始尺度）
    """
    model.eval()
    
    print(f"\n测试集样本数: {len(test_loader.dataset)}")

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
