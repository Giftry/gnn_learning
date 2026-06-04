
import torch
import os
import sys
import yaml as yaml_base
from .data_utils import load_data, split_and_prepare_data
from .model import MLP, GCN, ResGCN, GAT, TGCN, STGCN
from .train_eval import compute_metrics, evaluate_on_test
from .visualization import plot_test_results, plot_training_loss
import time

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
    """训练一个epoch"""
    model.train()
    epoch_loss, batch_count = 0.0, 0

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
        epoch_loss += loss.item()
        batch_count += 1

    return epoch_loss / batch_count if batch_count > 0 else 0


def run_training(config, train_seqs, adj_normalized, num_nodes):
    """完整的训练流程"""
    model_type = config["model"]["type"]
    seq_length = config["data"]["seq_length"]
    pred_length = config["data"]["pred_length"]
    
    # 根据模型类型确定输入维度
    if model_type in ["gcn", "resgcn", "gat"]:
        # 纯图模型：输入是 [batch, nodes, seq_len]，input_dim = seq_len
        input_dim = seq_length
    else:
        # 时空模型：输入是 [batch, seq_len, nodes, feat]，input_dim = feat_dim
        input_dim = train_seqs.shape[-1]
    
    print(f"开始训练{model_type.upper()}模型...")
    print(f"训练样本数: {train_seqs.shape[0]}, 输入维度: {input_dim}")
    
    model = build_model(config, num_nodes, input_dim)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = torch.nn.MSELoss()
    
    dataset = torch.utils.data.TensorDataset(train_seqs)
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True
    )
    
    losses = []
    for epoch in range(config["training"]["epochs"]):
        loss = train_model_epoch(
            model, dataloader, adj_normalized, optimizer, criterion, model_type, seq_length
        )
        losses.append(loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d}, Loss: {loss:.6f}")
    
    print("训练完成!")
    return model, losses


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
    train_seqs, test_seqs, adj_normalized, norm_stats = split_and_prepare_data(
        mid_data,
        mid_matrix,
        train_ratio=config["data"]["train_ratio"],
        seq_length=config["data"]["seq_length"],
        pred_length=config["data"]["pred_length"],
        k_hop=config["model"].get("k_hop", 1),
    )
    num_nodes = train_seqs.shape[2]
    
    # 3. 训练模型
    print("\n[3/4] 训练模型...")
    start_time = time.time()
    model, losses = run_training(config, train_seqs, adj_normalized, num_nodes)
    end_time = time.time()
    print(f"训练耗时: {end_time - start_time:.2f} 秒")
    
    # 4. 评估模型
    print("\n[4/4] 评估模型...")
    predictions, targets = evaluate_on_test(
        model,
        test_seqs,
        adj_normalized,
        config["model"]["type"],
        config["data"]["seq_length"],
        norm_stats,
        batch_size=config["training"]["batch_size"],
    )
    metrics = compute_metrics(predictions, targets)
    
    # 5. 可视化
    if config["visualization"]["plot"]:
        print("\n生成可视化结果...")
        plot_test_results(predictions, targets, num_nodes_to_plot=config["visualization"]["num_nodes_to_plot"])
        plot_training_loss(losses)
    
    return model, metrics, losses
