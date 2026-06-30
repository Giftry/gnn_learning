import torch
import numpy as np
from .data_utils import denormalize_data


def validate_model(model, val_loader, adj_normalized, criterion, n_his=20, pred_length=1):
    """
    在验证集上评估模型（用于早停监控）

    Args:
        model: 模型
        val_loader: 验证 DataLoader
        adj_normalized: 归一化邻接矩阵
        criterion: 损失函数
        n_his: 历史序列长度
        pred_length: 预测长度

    Returns:
        avg_val_loss: 平均验证损失
    """
    model.eval()
    val_loss = 0.0
    batch_count = 0

    with torch.no_grad():
        for batch_seq, in val_loader:
            batch_x = batch_seq[:, :n_his, :, :]
            batch_y = batch_seq[:, n_his:, :, :]
            
            output = model(batch_x, adj_normalized)
            
            # 处理输出形状
            is_multi_step = (pred_length > 1 and output.dim() == 3 and output.size(-1) == pred_length)
            
            if is_multi_step:
                batch_y_target = batch_y.transpose(1, 2).squeeze(-1)
            else:
                if output.dim() == 3:
                    output = output.squeeze(-1)
                batch_y_target = batch_y.squeeze(-1).squeeze(1)
            
            loss = criterion(output, batch_y_target)
            val_loss += loss.item()
            batch_count += 1

    return val_loss / batch_count if batch_count > 0 else 0.0


def evaluate_on_test(model, test_loader, adj_normalized, model_type="gcn", n_his=20, 
                     pred_length=1, norm_stats=None):
    """
    在测试集上评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试 DataLoader
        adj_normalized: 归一化邻接矩阵
        model_type: 模型类型
        n_his: 历史序列长度
        pred_length: 预测长度
        norm_stats: 归一化参数 {"mean": mean, "std": std}

    Returns:
        predictions: [test_samples, num_nodes] 或 [test_samples, num_nodes, pred_length]
        targets:     [test_samples, num_nodes] 或 [test_samples, num_nodes, pred_length]
    """
    model.eval()
    
    print(f"\n测试集样本数: {len(test_loader.dataset)}")

    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_seq, in test_loader:
            batch_x = batch_seq[:, :n_his, :, :]
            batch_y = batch_seq[:, n_his:, :, :]
            
            output = model(batch_x, adj_normalized)
            
            # 处理多步预测
            is_multi_step = (pred_length > 1 and output.dim() == 3 and output.size(-1) == pred_length)
            
            if is_multi_step:
                batch_y_target = batch_y.transpose(1, 2).squeeze(-1)
            else:
                if output.dim() == 3:
                    output = output.squeeze(-1)
                batch_y_target = batch_y.squeeze(-1).squeeze(1)
            
            all_preds.append(output)
            all_targets.append(batch_y_target)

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
    print("测试集评估结果")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    print("=" * 40)

    return metrics
