
import matplotlib.pyplot as plt
import numpy as np


def plot_test_results(predictions, targets, num_nodes_to_plot=4, save_path="test_predictions.png"):
    """
    可视化测试集预测结果

    Args:
        predictions: 预测值 [test_len, num_nodes]
        targets: 真实值 [test_len, num_nodes]
        num_nodes_to_plot: 要展示的节点数量
        save_path: 保存路径
    """
    pred_np = predictions.numpy()
    true_np = targets.numpy()
    test_length = pred_np.shape[0]
    time_steps = np.arange(test_length)

    node_indices = np.linspace(0, pred_np.shape[1] - 1, num_nodes_to_plot, dtype=int)

    fig, axes = plt.subplots(num_nodes_to_plot, 1, figsize=(14, 3 * num_nodes_to_plot), sharex=True)
    if num_nodes_to_plot == 1:
        axes = [axes]

    for ax, node_idx in zip(axes, node_indices):
        ax.plot(time_steps, true_np[:, node_idx], label="True", color="blue", linewidth=1.5)
        ax.plot(time_steps, pred_np[:, node_idx], label="Predicted", color="red", linewidth=1.5, alpha=0.8)
        ax.set_title(f"Node {node_idx}", fontsize=12)
        ax.set_ylabel("Traffic")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Step (Test Set)")
    plt.suptitle("Test Set: Predictions vs Ground Truth", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_loss(losses, smoothed_losses=None, save_path="training_loss.png"):
    """
    绘制训练损失曲线（支持原始loss和EMA平滑loss）

    Args:
        losses: 原始损失列表
        smoothed_losses: EMA平滑后的损失列表（可选）
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 4))
    
    # 绘制原始loss
    plt.plot(losses, color="#1f77b4", linewidth=1.5, alpha=0.6, label="Raw Loss")
    
    # 绘制平滑后的loss
    if smoothed_losses is not None:
        plt.plot(smoothed_losses, color="#ff7f0e", linewidth=2, label="EMA Smoothed")
    
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
