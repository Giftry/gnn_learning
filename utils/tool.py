import torch
import time
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from src.data_utils import denormalize_data
import seaborn as sns

def train_epoch(model, train_loader, adj, optimizer, criterion, n_his,device):
    """训练一个 epoch"""
    model.train()
    epoch_loss, batch_count = 0.0, 0
    
    for batch_seq, in train_loader:  # batch_seq: [B, T, N, C]
        batch_seq = batch_seq.to(device)
        optimizer.zero_grad()
        
        # 输入取前 n_his 步，目标取后 pred_length 步
        batch_x = batch_seq[:, :n_his, :, :]   # [B, n_his, N, C]
        batch_y = batch_seq[:, n_his:, :, :]   # [B, pred_length, N, C]
        
        output = model(batch_x, adj)  # [B, pred_length, N]
        
        # batch_y: [B, pred_length, N, C] -> [B, pred_length, N]
        if batch_y.dim() == 4:
            batch_y = batch_y.squeeze(-1)  # [B, pred_length, N]
        
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        batch_count += 1
    
    return epoch_loss / batch_count if batch_count > 0 else 0


def validate_epoch(model, val_loader, adj, criterion, n_his,device):
    """验证一个 epoch"""
    model.eval()
    epoch_loss, batch_count = 0.0, 0
    
    with torch.no_grad():
        for batch_seq, in val_loader:
            batch_seq = batch_seq.to(device)
            batch_x = batch_seq[:, :n_his, :, :]
            batch_y = batch_seq[:, n_his:, :, :]
            
            output = model(batch_x, adj)
            
            if batch_y.dim() == 4:
                batch_y = batch_y.squeeze(-1)
            
            loss = criterion(output, batch_y)
            epoch_loss += loss.item()
            batch_count += 1
    
    return epoch_loss / batch_count if batch_count > 0 else 0


class EarlyStopping:
    """早停机制：监控验证损失，连续 patience 个 epoch 没有改善则停止"""
    def __init__(self, patience=10, min_delta=1e-4, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
            if self.verbose:
                print(f'Validation loss 改善: {val_loss:.6f}')
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
            if self.verbose:
                print(f'Validation loss 改善: {val_loss:.6f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'Validation loss 未改善: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f'早停触发！连续 {self.patience} 个 epoch 验证损失未改善')
    
    def restore_best_model(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            if self.verbose:
                print('恢复最佳模型权重')


def train_with_early_stopping(model, train_loader, val_loader, adj, optimizer, criterion, 
                                n_his,device, pred_length=1, max_epochs=100, patience=20):
    """带早停的训练流程"""
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    history = {'train_loss': [], 'val_loss': []}
    print(f'训练开始，最大 {max_epochs} epochs，早停 patience={patience}')
    print('开始时间:', time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time())))
    print(f'n_his={n_his}, pred_length={pred_length}')
    print('=' * 60)
    
    for epoch in range(max_epochs):
        train_loss = train_epoch(model, train_loader, adj, optimizer, criterion, n_his,device)
        val_loss = validate_epoch(model, val_loader, adj, criterion, n_his,device)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f'Epoch {epoch+1}/{max_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        # 早停检查
        early_stopping(val_loss, model)
        
        if early_stopping.early_stop:
            print(f'早停于 Epoch {epoch+1}')
            break
    
    # 恢复最佳模型
    early_stopping.restore_best_model(model)
    print('=' * 60)
    print(f'训练完成！最佳验证损失: {early_stopping.best_loss:.6f}')
    print('结束时间:', time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time())))
    return history, early_stopping.best_loss


def evaluate_model(model, test_loader, adj, n_his, device, norm_stats=None):
    """评估模型，返回预测值和真实值"""
    model.eval()
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for batch_seq, in test_loader:
            batch_seq = batch_seq.to(device)
            batch_x = batch_seq[:, :n_his, :, :]
            batch_y = batch_seq[:, n_his:, :, :]
            
            output = model(batch_x, adj)  # [B, pred_length, N]
            
            if batch_y.dim() == 4:
                batch_y = batch_y.squeeze(-1)
            
            all_preds.append(output)
            all_targets.append(batch_y)
    
    predictions = torch.cat(all_preds, dim=0)  # [num_samples, pred_length, N]
    targets = torch.cat(all_targets, dim=0)    # [num_samples, pred_length, N]
    
    # 反归一化
    if norm_stats is not None:
        predictions = denormalize_data(predictions, norm_stats['mean'], norm_stats['std'])
        targets = denormalize_data(targets, norm_stats['mean'], norm_stats['std'])
    
    return predictions, targets


def compute_metrics(predictions, targets):
    """计算评估指标"""

    if predictions.device != torch.device('cpu'):
        predictions = predictions.cpu()
        targets = targets.cpu()

    pred_np = predictions.numpy().flatten()
    true_np = targets.numpy().flatten()
    
    mae = mean_absolute_error(true_np, pred_np)
    rmse = np.sqrt(mean_squared_error(true_np, pred_np))
    mape = np.mean(np.abs((true_np - pred_np) / (true_np + 1e-8))) * 100
    r2 = r2_score(true_np, pred_np)
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


def plot_training_history(history):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 4),dpi=200)
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def plot_test_results(predictions, targets, num_nodes_to_plot=4, pred_step=0, save_path="test_predictions.png"):
    """
    可视化测试集预测结果

    Args:
        predictions: 预测值，形状为 [test_samples, num_nodes] 或 [test_samples, num_nodes, pred_length]
        targets: 真实值，形状为 [test_samples, num_nodes] 或 [test_samples, num_nodes, pred_length]
        num_nodes_to_plot: 要展示的节点数量
        pred_step: 当 pred_length > 1 时，选择绘制哪个预测步 (0 到 pred_length-1)
        save_path: 保存路径
    """
    predictions = torch.permute(predictions, (0, 2, 1)) if predictions.ndim == 3 else predictions
    targets = torch.permute(targets, (0, 2, 1)) if targets.ndim == 3 else targets

    if predictions.device != torch.device('cpu'):
        predictions = predictions.cpu()
        targets = targets.cpu()
    
    pred_np = predictions.numpy()
    true_np = targets.numpy()

    # 处理多步预测的情况：只绘制指定的 pred_step
    if pred_np.ndim == 3:
        # 形状: [test_samples, num_nodes, pred_length]
        pred_np = pred_np[:, :, pred_step]
        true_np = true_np[:, :, pred_step]
    
    test_length = pred_np.shape[0]
    time_steps = np.arange(test_length)

    node_indices = np.linspace(0, pred_np.shape[1] - 1, num_nodes_to_plot, dtype=int)

    fig, axes = plt.subplots(num_nodes_to_plot, 1, figsize=(14, 3 * num_nodes_to_plot), sharex=True)
    if num_nodes_to_plot == 1:
        axes = [axes]

    for ax, node_idx in zip(axes, node_indices):
        ax.plot(time_steps, true_np[:, node_idx], label="True", color="blue", linewidth=0.5)
        ax.plot(time_steps, pred_np[:, node_idx], label="Predicted", color="red", linewidth=0.5, alpha=0.8)
        ax.set_title(f"Node {node_idx}", fontsize=12)
        ax.set_ylabel("Traffic")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Step (Test Set)")
    plt.suptitle("Test Set: Predictions vs Ground Truth", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

def plot_spatial_attention(spatial_weights, sample_idx=0, time_step=0, aggregate=True):
    """
    可视化空间注意力权重
    
    Args:
        spatial_weights: 空间注意力权重，形状 [batch, time_steps, num_nodes, num_nodes]
        sample_idx: 批次中的样本索引（当 aggregate=False 时使用）
        time_step: 时间步索引（当 aggregate=False 时使用）
        aggregate: 是否对 batch 和 time_steps 取均值，默认 True
    """
    if isinstance(spatial_weights, list):
        spatial_weights = spatial_weights[0]
    
    if aggregate:
        # 对 batch 和 time_steps 取均值
        attn = spatial_weights.mean(dim=[0, 1]).detach().cpu().numpy()
        title = 'Spatial Attention Weights (Mean over Batch & Time Steps)'
    else:
        # 取单个样本和时间步
        attn = spatial_weights[sample_idx, time_step].detach().cpu().numpy()
        title = f'Spatial Attention Weights (Sample {sample_idx}, Time {time_step})'
    
    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(attn, cmap='viridis', cbar=True)
    ax.set_title(title)
    ax.set_xlabel('Target Node')
    ax.set_ylabel('Source Node')
    plt.show()
    
    # 计算并显示节点重要性
    node_importance = attn.sum(axis=0)
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(node_importance)), node_importance)
    plt.title('Node Importance from Spatial Attention')
    plt.xlabel('Node Index')
    plt.ylabel('Attention Sum')
    plt.show()


def plot_temporal_attention(temporal_weights, sample_idx=0, node_idx=0, aggregate=True):
    """
    可视化时间注意力权重
    
    Args:
        temporal_weights: 时间注意力权重，形状 [batch, num_nodes, time_steps, time_steps]
        sample_idx: 批次中的样本索引（当 aggregate=False 时使用）
        node_idx: 节点索引（当 aggregate=False 时使用）
        aggregate: 是否对 batch 和 nodes 取均值，默认 True
    """
    if isinstance(temporal_weights, list):
        temporal_weights = temporal_weights[0]
    
    if aggregate:
        # 对 batch 和 nodes 取均值
        attn = temporal_weights.mean(dim=[0, 1]).detach().cpu().numpy()
        title = 'Temporal Attention Weights (Mean over Batch & Nodes)'
    else:
        # 取单个样本和节点
        attn = temporal_weights[sample_idx, node_idx].detach().cpu().numpy()
        title = f'Temporal Attention Weights (Sample {sample_idx}, Node {node_idx})'
    
    plt.figure(figsize=(12, 8))
    ax = sns.heatmap(attn, cmap='viridis', cbar=True)
    ax.set_title(title)
    ax.set_xlabel('Target Time Step')
    ax.set_ylabel('Source Time Step')
    plt.show()

    
def plot_attention_dynamics(spatial_weights, temporal_weights, sample_idx=0):
    """
    可视化注意力权重随时间的动态变化
    
    Args:
        spatial_weights: 空间注意力权重列表
        temporal_weights: 时间注意力权重列表
        sample_idx: 批次中的样本索引
    """
    # 空间注意力的动态变化
    plt.figure(figsize=(15, 8))
    for t in range(min(5, spatial_weights[0].size(1))):
        attn = spatial_weights[0][sample_idx, t].detach().cpu().numpy()
        avg_attn = attn.mean(axis=0)
        plt.plot(avg_attn, label=f'Time Step {t}')
    
    plt.title('Spatial Attention Dynamics')
    plt.xlabel('Node Index')
    plt.ylabel('Average Attention')
    plt.legend()
    plt.show()
    
    # 时间注意力的动态变化
    plt.figure(figsize=(15, 8))
    for node in range(min(5, temporal_weights[0].size(1))):
        attn = temporal_weights[0][sample_idx, node].detach().cpu().numpy()
        avg_attn = attn.mean(axis=0)
        plt.plot(avg_attn, label=f'Node {node}')
    
    plt.title('Temporal Attention Dynamics')
    plt.xlabel('Time Step')
    plt.ylabel('Average Attention')
    plt.legend()
    plt.show()