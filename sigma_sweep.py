import torch
import numpy as np
import pandas as pd
import os

# 加载邻接矩阵
adj_raw = pd.read_csv(os.path.join('PeMSD7_Full', 'PeMSD7_W_228.csv'), header=None).values
adj = torch.tensor(adj_raw, dtype=torch.float32)
num_nodes = 228
W = adj / 10000.0  # 距离缩放（米→万米）
identity_mask = torch.eye(num_nodes)

print('=' * 90)
print('不同 sigma2 值的效果对比')
print('=' * 90)
print(f"{'sigma2':>7} | {'相似度范围':>12} | {'均值':>7} | {'邻居>0.1':>9} | {'邻居>0.01':>10} | {'自环:邻居':>10} | {'行和':>7}")
print('-' * 90)

for sigma2 in [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]:
    # 高斯核
    similarity = torch.exp(-W**2 / sigma2) * (1 - identity_mask)
    
    # 统计
    sim_min = similarity[similarity > 0].min().item()
    sim_max = similarity.max().item()
    sim_mean = similarity.mean().item()
    neighbors_01 = (similarity > 0.1).sum(dim=1).float().mean().item()
    neighbors_001 = (similarity > 0.01).sum(dim=1).float().mean().item()
    
    # 自适应自环 + 归一化
    row_means = similarity.sum(dim=1) / (similarity > 0).sum(dim=1).float().clamp(min=1)
    adj_with_self = similarity + identity_mask * row_means.unsqueeze(1)
    rowsum = adj_with_self.sum(1)
    d_inv_sqrt = torch.rsqrt(rowsum)
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    adj_norm = torch.mm(torch.mm(d_mat_inv_sqrt, adj_with_self), d_mat_inv_sqrt)
    
    # 归一化后的统计
    diag_mean = torch.diag(adj_norm).mean().item()
    offdiag = adj_norm.clone()
    offdiag[torch.arange(num_nodes), torch.arange(num_nodes)] = 0
    offdiag_mean = offdiag[offdiag > 0].mean().item()
    ratio = diag_mean / offdiag_mean if offdiag_mean > 0 else 0
    row_sum_mean = adj_norm.sum(1).mean().item()
    
    print(f"{sigma2:>7.2f} | {sim_min:.2f}-{sim_max:.2f} | {sim_mean:>6.3f} | {neighbors_01:>9.1f} | {neighbors_001:>10.1f} | {ratio:>9.2f}:1 | {row_sum_mean:>7.4f}")

print('=' * 90)

# 分析特定距离的相似度衰减
print()
print('相似度衰减曲线（不同距离对应的相似度值）:')
print('=' * 90)
print(f"{'距离(km)':>10}", end='')
for sigma2 in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
    print(f" | s={sigma2:>4.1f}", end='')
print()
print('-' * 90)

for distance_km in [0.5, 1, 2, 3, 5, 10, 15, 20, 30, 50]:
    w = distance_km / 10.0
    print(f"{distance_km:>10.0f}", end='')
    for sigma2 in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        sim = np.exp(-w**2 / sigma2)
        print(f" | {sim:>7.4f}", end='')
    print()

print('=' * 90)

# 统计你的数据实际距离分布
print()
print('你的 PeMSD7 数据的距离分布:')
print('=' * 90)
adj_numpy = adj.numpy()
# 取非对角线元素
upper_tri = adj_numpy[np.triu_indices(num_nodes, k=1)]
print(f"  范围: {upper_tri.min():.0f} ~ {upper_tri.max():.0f} 米")
print(f"  均值: {upper_tri.mean():.0f} 米")
print(f"  中位数: {np.median(upper_tri):.0f} 米")
print(f"  标准差: {np.std(upper_tri):.0f} 米")

# 百分位数
for p in [5, 10, 25, 50, 75, 90, 95]:
    val = np.percentile(upper_tri, p)
    print(f"  {p:>2d}% 分位: {val:.0f} 米 ({val/1000:.1f} km)")

print('=' * 90)
print()
print('结论建议:')
print('  sigma2 太小 (0.01~0.1): 图太稀疏，邻居太少，空间信息无法传播')
print('  sigma2 适中 (0.5~2.0): 图有合理结构，近处权重高，远处权重低')
print('  sigma2 太大 (5~50): 接近全连接均匀图，区分度不足')
print()
print('  根据你的数据(平均17km, 中位数16.5km):')
print('  推荐 sigma2 = 1.0 ~ 2.0')
print('    - 5km 内节点: 相似度 0.78~0.88')
print('    - 10km 内节点: 相似度 0.37~0.61')
print('    - 15km 内节点: 相似度 0.11~0.33')
print('    - 20km 外节点: 相似度 0.02~0.14 (仍有少量连接)')
