import torch
import os
import sys
import numpy as np
from .data_utils import load_data, split_and_prepare_data
from .model import MLP, GCN, ResGCN, GAT, TGCN, STGCN, ASTGCN
from .train_eval import compute_metrics, evaluate_on_test, validate_model
from .visualization import plot_test_results, plot_training_loss

MODEL_MAP = {
    "gcn": GCN,
    "mlp": MLP,
    "resgcn": ResGCN,
    "gat": GAT,
    "tgcn": TGCN,
    "stgcn": STGCN,
    "astgcn": ASTGCN,
}


def build_model(config, num_nodes, input_dim):
    """根据配置构建模型
    
    Args:
        config: 配置字典
        num_nodes: 节点数量
        input_dim: 输入维度 (n_his: 历史时间步长)
    """
    model_type = config["model"]["type"]
    hidden_dims = config["model"]["hidden_dims"]
    dropout = config["model"].get("dropout", 0.1)
    n_his = config["data"]["seq_length"]
    pred_length = config["data"]["pred_length"]

    ModelClass = MODEL_MAP.get(model_type.lower())
    if ModelClass is None:
        raise ValueError(f"未知模型类型: {model_type}")

    if model_type.lower() in ["stgcn", "simplesticn", "astgcn"]:
        Kt = config["model"].get("Kt", 3)
        hidden_dim = hidden_dims[0] if hidden_dims else 64

        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=1,
            hidden_dim=hidden_dim,
            output_dim=pred_length,
            Kt=Kt,
            dropout=dropout
        )
    elif model_type.lower() == "gat":
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=1,
            hidden_dims=hidden_dims[:-1],
            output_dim=1,
            dropout=dropout,
            alpha=config["model"].get("alpha", 0.2),
            n_heads=config["model"].get("n_heads", 4)
        )
    elif model_type.lower() == "mlp":
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=pred_length,
            dropout=dropout
        )
    elif model_type.lower() in ["gcn", "resgcn"]:
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=pred_length,
            dropout=dropout
        )
    elif model_type.lower() == "tgcn":
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=1,
            hidden_dims=hidden_dims,
            output_dim=pred_length,
            dropout=dropout
        )
    else:
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=1,
            dropout=dropout
        )

    return model


def train_model_epoch(model, train_loader, adj_normalized, optimizer, criterion, model_type, n_his, pred_length=1):
    """训练一个epoch，返回平均loss和所有batch的loss列表"""
    model.train()
    epoch_loss, batch_count = 0.0, 0
    batch_losses = []

    for batch_seq, in train_loader:
        optimizer.zero_grad()
        
        batch_x = batch_seq[:, :n_his, :, :]
        batch_y = batch_seq[:, n_his:, :, :]
        
        output = model(batch_x, adj_normalized)
        
        is_multi_step = (pred_length > 1 and output.dim() == 3 and output.size(-1) == pred_length)
        
        if is_multi_step:
            batch_y_target = batch_y.transpose(1, 2).squeeze(-1)
        else:
            if output.dim() == 3:
                output = output.squeeze(-1)
            batch_y_target = batch_y.squeeze(-1).squeeze(1)
        
        loss = criterion(output, batch_y_target)
        loss.backward()
        optimizer.step()
        
        batch_loss = loss.item()
        epoch_loss += batch_loss
        batch_count += 1
        batch_losses.append(batch_loss)

    avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
    return avg_loss, batch_losses


def run_training(config, train_loader, val_loader, adj_normalized, num_nodes):
    """完整的训练流程，包含验证和早停"""
    model_type = config["model"]["type"]
    n_his = config["data"]["seq_length"]
    pred_length = config["data"]["pred_length"]

    input_dim = n_his

    print(f"开始训练{model_type.upper()}模型...")
    print(f"训练样本数: {len(train_loader.dataset)}, 验证样本数: {len(val_loader.dataset)}, 输入维度: {input_dim}")

    model = build_model(config, num_nodes, input_dim)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = torch.nn.MSELoss()

    early_stopping_patience = config["training"].get("early_stopping_patience", 20)
    min_val_loss = float("inf")
    epochs_without_improvement = 0
    best_model_state = None
    best_epoch = 0

    losses = []
    val_losses = []
    smoothed_losses = []
    ema_alpha = 0.1

    print(f"\n训练开始，最大 {config['training']['epochs']} 个epoch")
    print(f"早停耐心值: {early_stopping_patience}")
    print("=" * 60)

    for epoch in range(config["training"]["epochs"]):
        avg_loss, batch_losses = train_model_epoch(
            model, train_loader, adj_normalized, optimizer, criterion, model_type, n_his, pred_length=pred_length
        )
        losses.append(avg_loss)

        avg_val_loss = validate_model(
            model, val_loader, adj_normalized, criterion, n_his, pred_length
        )
        val_losses.append(avg_val_loss)

        if epoch == 0:
            smoothed_loss = avg_loss
        else:
            smoothed_loss = ema_alpha * avg_loss + (1 - ema_alpha) * smoothed_losses[-1]
        smoothed_losses.append(smoothed_loss)

        if avg_val_loss < min_val_loss:
            min_val_loss = avg_val_loss
            epochs_without_improvement = 0
            best_epoch = epoch
            best_model_state = model.state_dict().copy()
        else:
            epochs_without_improvement += 1

        if epoch % 5 == 0:
            lr = optimizer.param_groups[0]['lr']
            batch_std = torch.tensor(batch_losses).std().item() if len(batch_losses) > 1 else 0
            print(f"Epoch {epoch:4d} | TrainLoss: {avg_loss:.6f} | ValLoss: {avg_val_loss:.6f} | "
                  f"Smoothed: {smoothed_loss:.6f} | BatchStd: {batch_std:.6f} | LR: {lr:.6e}")

        if epochs_without_improvement >= early_stopping_patience:
            print(f"\n早停触发！连续 {early_stopping_patience} 个epoch验证损失未改善")
            print(f"最佳Epoch: {best_epoch}, 最佳验证损失: {min_val_loss:.6f}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n已加载最佳模型 (Epoch {best_epoch})")

    print("=" * 60)
    print("训练完成!")
    return model, losses, val_losses, smoothed_losses


def run_pipeline(config):
    """完整的pipeline流程"""
    print("=" * 60)
    print(f"PeMSD7 {config['model']['type'].upper()} 交通流量预测")
    print("=" * 60)

    print("\n[1/5] 加载数据...")
    mid_data, mid_matrix = load_data(
        config["data"]["data_dir"],
        num_nodes=config["data"]["num_nodes"]
    )

    print("\n[2/5] 准备数据...")
    
    train_loader, val_loader, test_loader, adj_normalized, norm_stats = split_and_prepare_data(
        mid_data,
        mid_matrix,
        train_ratio=config["data"].get("train_ratio", 0.7),
        val_ratio=config["data"].get("val_ratio", 0.1),
        seq_length=config["data"]["seq_length"],
        pred_length=config["data"]["pred_length"],
        batch_size=config["training"]["batch_size"],
    )

    sample_shape = train_loader.dataset[0][0].shape
    num_nodes = sample_shape[1]
    input_dim = config["data"]["seq_length"]

    print("\n[3/5] 训练模型...")
    model, losses, val_losses, smoothed_losses = run_training(
        config, train_loader, val_loader, adj_normalized, num_nodes
    )

    print("\n[4/5] 评估模型...")
    predictions, targets = evaluate_on_test(
        model,
        test_loader,
        adj_normalized,
        config["model"]["type"],
        config["data"]["seq_length"],
        config["data"]["pred_length"],
        norm_stats,
    )
    metrics = compute_metrics(predictions, targets)

    if config["visualization"]["plot"]:
        print("\n[5/5] 生成可视化结果...")
        plot_test_results(predictions, targets, num_nodes_to_plot=config["visualization"]["num_nodes_to_plot"])
        plot_training_loss(losses, smoothed_losses, val_losses)

    return model, metrics, losses, val_losses
