import torch
import os
import sys
import yaml as yaml_base
from .data_utils import load_data, split_and_prepare_data
from .model import MLP, GCN, ResGCN, GAT, TGCN, STGCN
from .train_eval import compute_metrics, evaluate_on_test
from .visualization import plot_test_results, plot_training_loss

MODEL_MAP = {
    "gcn": GCN,
    "mlp": MLP,
    "resgcn": ResGCN,
    "gat": GAT,
    "tgcn": TGCN,
    "stgcn": STGCN,
}


def load_model_config(model_type: str, config_dir: str = None):
    """加载指定模型的配置"""
    if config_dir is None:
        config_dir = os.path.join(os.path.dirname(__file__), "configs")
    
    config_path = os.path.join(config_dir, f"{model_type.lower()}.yaml")
    
    if not os.path.exists(config_path):
        return None
    
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml_base.safe_load(f)


def build_model(config, num_nodes, input_dim):
    """根据配置构建模型"""
    model_type = config["model"]["type"]
    hidden_dims = config["model"]["hidden_dims"]
    dropout = config["model"].get("dropout", 0.1)

    ModelClass = MODEL_MAP.get(model_type.lower())
    if ModelClass is None:
        raise ValueError(f"未知模型类型: {model_type}")

    if model_type.lower() == "gat":
        model = ModelClass(
            num_nodes=num_nodes,
            input_dim=input_dim,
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
            output_dim=1,
            seq_length=config["data"]["seq_length"],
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


def train_model_epoch(model, train_loader, adj_normalized, optimizer, criterion, model_type, seq_length):
    """训练一个epoch，返回平均loss和所有batch的loss列表"""
    model.train()
    epoch_loss, batch_count = 0.0, 0
    batch_losses = []  # 记录每个batch的loss

    for batch_seq, in train_loader:
        optimizer.zero_grad()
        
        # 分离输入和标签
        # X: 前 seq_length 个时间步
        # y: 后面的 pred_length 个时间步
        batch_x = batch_seq[:, :seq_length, :, :]
        batch_y = batch_seq[:, seq_length:, :, :].squeeze(-1)  # [batch, pred_length, nodes]
        
        if model_type in ["gcn", "resgcn", "gat"]:
            # 纯图模型：[batch, seq_len, nodes, feat] -> [batch, nodes, seq_len]
            batch_x = batch_x.transpose(1, 2).squeeze(-1)
        
        output = model(batch_x, adj_normalized).squeeze(-1)  # [batch, nodes]
        loss = criterion(output, batch_y.squeeze(1))  # batch_y 是 [batch, 1, nodes] -> [batch, nodes]
        loss.backward()
        optimizer.step()
        
        batch_loss = loss.item()
        epoch_loss += batch_loss
        batch_count += 1
        batch_losses.append(batch_loss)

    avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
    return avg_loss, batch_losses


def run_training(config, train_loader, adj_normalized, num_nodes):
    """完整的训练流程"""
    model_type = config["model"]["type"]
    seq_length = config["data"]["seq_length"]
    
    # 从 train_loader 获取数据集的第一个样本的形状来确定 input_dim
    # train_loader.dataset 是 TensorDataset，从中获取一个样本的形状
    sample_shape = train_loader.dataset[0][0].shape  # [seq_length + pred_length, num_nodes, 1]
    
    # 根据模型类型确定输入维度
    if model_type in ["gcn", "resgcn", "gat"]:
        # 纯图模型：输入是 [batch, nodes, seq_len]，input_dim = seq_len
        input_dim = seq_length
    else:
        # 时空模型：输入是 [batch, seq_len, nodes, feat]，input_dim = feat_dim
        input_dim = sample_shape[-1]
    
    print(f"开始训练{model_type.upper()}模型...")
    print(f"训练样本数: {len(train_loader.dataset)}, 输入维度: {input_dim}")
    
    model = build_model(config, num_nodes, input_dim)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = torch.nn.MSELoss()
    
    losses = []
    smoothed_losses = []  # EMA平滑后的loss
    ema_alpha = 0.1  # EMA系数，越小越平滑
    
    print(f"\n训练开始，共 {config['training']['epochs']} 个epoch")
    print("=" * 60)
    
    for epoch in range(config["training"]["epochs"]):
        avg_loss, batch_losses = train_model_epoch(
            model, train_loader, adj_normalized, optimizer, criterion, model_type, seq_length
        )
        losses.append(avg_loss)
        
        # EMA平滑
        if epoch == 0:
            smoothed_loss = avg_loss
        else:
            smoothed_loss = ema_alpha * avg_loss + (1 - ema_alpha) * smoothed_losses[-1]
        smoothed_losses.append(smoothed_loss)
        
        # 每隔一定epoch打印详细信息
        if epoch % 5 == 0:
            lr = optimizer.param_groups[0]['lr']
            batch_std = torch.tensor(batch_losses).std().item() if len(batch_losses) > 1 else 0
            print(f"Epoch {epoch:4d} | Loss: {avg_loss:.6f} | Smoothed: {smoothed_loss:.6f} | "
                  f"BatchStd: {batch_std:.6f} | LR: {lr:.6e}")
    
    print("=" * 60)
    print("训练完成!")
    return model, losses, smoothed_losses


def run_pipeline(config):
    """完整的pipeline流程"""
    print("=" * 60)
    print(f"PeMSD7 {config['model']['type'].upper()} 交通流量预测")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    mid_data, mid_matrix = load_data(
        config["data"]["data_dir"],
        num_nodes=config["data"]["num_nodes"]
    )
    
    # 2. 准备数据
    print("\n[2/4] 准备数据...")
    train_loader, test_loader, adj_normalized, norm_stats = split_and_prepare_data(
        mid_data,
        mid_matrix,
        train_ratio=config["data"]["train_ratio"],
        seq_length=config["data"]["seq_length"],
        pred_length=config["data"]["pred_length"],
        k_hop=config["model"].get("k_hop", 1),
        batch_size=config["training"]["batch_size"],
    )
    
    # 获取 num_nodes
    sample_shape = train_loader.dataset[0][0].shape
    num_nodes = sample_shape[1]
    
    # 3. 训练模型
    print("\n[3/4] 训练模型...")
    model, losses, smoothed_losses = run_training(config, train_loader, adj_normalized, num_nodes)
    
    # 4. 评估模型
    print("\n[4/4] 评估模型...")
    predictions, targets = evaluate_on_test(
        model,
        test_loader,
        adj_normalized,
        config["model"]["type"],
        config["data"]["seq_length"],
        norm_stats,
    )
    metrics = compute_metrics(predictions, targets)
    
    # 5. 可视化
    if config["visualization"]["plot"]:
        print("\n生成可视化结果...")
        plot_test_results(predictions, targets, num_nodes_to_plot=config["visualization"]["num_nodes_to_plot"])
        plot_training_loss(losses, smoothed_losses)
    
    return model, metrics, losses
