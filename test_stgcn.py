"""测试 STGCN 核心组件"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np

# 测试 STGCN 层组件
print("=" * 60)
print("测试 STGCN 核心组件")
print("=" * 60)

# 1. 测试切比雪夫多项式计算
print("\n[1] 测试切比雪夫多项式计算...")
from src.model.layers import compute_cheb_polynomials

num_nodes = 4
adj = np.array([
    [0, 1, 1, 0],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [0, 1, 1, 0]
])

Ks = 3
cheb_polys = compute_cheb_polynomials(adj, Ks)
print(f"  ✓ 切比雪夫多项式计算成功: {cheb_polys.shape}")

# 2. 测试 STConvBlock
print("\n[2] 测试 STConvBlock...")
from src.model.layers import STConvBlock

st_block = STConvBlock(c_in=1, c_out=64, n_route=num_nodes, Ks=3, Kt=3)
x = torch.randn(4, 12, num_nodes, 1)  # [B, T=12, N, C_in=1]
cheb_polys_tensor = torch.tensor(cheb_polys, dtype=torch.float32)
output = st_block(x, cheb_polys_tensor)
print(f"  输入形状: {x.shape}")
print(f"  输出形状: {output.shape}")
print(f"  ✓ STConvBlock 测试成功")

# 3. 测试完整 STGCN 模型 (使用 STConvBlock 作为输出)
print("\n[3] 测试简化版 STGCN...")
from src.model.stgcn import STGCN

stgcn = STGCN(
    num_nodes=num_nodes,
    input_dim=1,
    hidden_dims=[64],  # 单个 block
    output_dim=9,
    Ks=3,
    Kt=3
)

x = torch.randn(4, 12, num_nodes, 1)  # [B, n_his=12, N, feat_dim=1]
print(f"  输入形状: {x.shape}")
output = stgcn(x, cheb_polynomials=cheb_polys_tensor)
print(f"  输出形状: {output.shape}")
print(f"  ✓ 简化版 STGCN 测试成功")

# 4. 打印模型参数统计
print("\n" + "=" * 60)
print("STGCN 模型参数统计")
print("=" * 60)
total_params = sum(p.numel() for p in stgcn.parameters())
trainable_params = sum(p.numel() for p in stgcn.parameters() if p.requires_grad)
print(f"总参数量: {total_params:,}")
print(f"可训练参数: {trainable_params:,}")

print("\n" + "=" * 60)
print("所有测试通过！STGCN 架构重新设计完成！")
print("=" * 60)
