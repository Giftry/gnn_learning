
# PeMSD7 GCN 交通预测项目 Code Wiki

## 目录
1. [项目概述](#1-项目概述)
2. [项目结构](#2-项目结构)
3. [核心模块详解](#3-核心模块详解)
4. [关键类与函数](#4-关键类与函数)
5. [数据处理流程](#5-数据处理流程)
6. [训练与评估流程](#6-训练与评估流程)
7. [依赖关系](#7-依赖关系)
8. [运行方式](#8-运行方式)

---

## 1. 项目概述

### 1.1 项目简介
这是一个基于图卷积神经网络（Graph Convolutional Network, GCN）的交通流量预测项目。项目使用 PeMSD7 数据集，该数据集包含加州高速公路系统的交通流量数据，通过图神经网络学习路网的空间拓扑结构和时间序列模式，实现对未来交通流量的预测。

### 1.2 核心功能
- 图卷积神经网络模型定义
- 交通时间序列数据处理
- 邻接矩阵归一化
- 模型训练与评估
- 预测结果可视化

### 1.3 技术栈
- **深度学习框架**: PyTorch
- **数据处理**: NumPy, Pandas
- **可视化**: Matplotlib

---

## 2. 项目结构

```
PeMSD7/
├── PeMSD7_Full/                  # 数据集目录
│   ├── PeMSD7_V_1026.csv        # 1026个节点的交通流量数据
│   ├── PeMSD7_V_228.csv         # 228个节点的交通流量数据
│   ├── PeMSD7_W_1026.csv        # 1026个节点的邻接矩阵
│   └── PeMSD7_W_228.csv        # 228个节点的邻接矩阵
├── src/                           # 源代码目录
│   ├── __init__.py               # 包初始化文件
│   ├── model.py                  # 模型定义 (GraphConvolution, GCN)
│   ├── data_utils.py             # 数据处理工具
│   ├── train_eval.py             # 训练和评估
│   └── visualization.py          # 可视化
├── main.py                        # 主入口文件
├── requirements.txt               # 依赖
├── main.ipynb                     # 原始 notebook (保留)
└── CODE_WIKI.md                   # 项目文档
```

### 2.1 数据集说明
- **V 文件（流量数据）**: 时间序列的交通流量数据，形状为 [时间步, 节点数]
- **W 文件（邻接矩阵）**: 表示道路网络拓扑结构的邻接矩阵，形状为 [节点数, 节点数]

---

## 3. 核心模块详解

### 3.1 模型定义模块 (src/model.py)
该模块实现了自定义的图卷积层和完整的GCN网络结构。

### 3.2 数据处理模块 (src/data_utils.py)
负责数据加载、邻接矩阵归一化和时间序列样本构建。

### 3.3 训练评估模块 (src/train_eval.py)
实现训练循环、测试评估和指标计算。

### 3.4 可视化模块 (src/visualization.py)
提供训练损失曲线和预测结果的可视化功能。

---

## 4. 关键类与函数

### 4.1 GraphConvolution 类
**文件位置**: [model.py](file:///d:/program/daily_code/GNN/PeMSD7/src/model.py#L7-L29)

```python
class GraphConvolution(nn.Module):
    """自定义图卷积层"""
```

**功能**: 实现图卷积操作，计算公式为 \( Y = \tilde{A} X W + b \)

**参数**:
- `input_dim`: 输入特征维度
- `output_dim`: 输出特征维度
- `bias`: 是否使用偏置项

**方法**:
- `reset_parameters()`: 初始化权重参数，使用Xavier均匀初始化
- `forward(x, adj)`: 前向传播，执行图卷积操作

---

### 4.2 GCN 类
**文件位置**: [model.py](file:///d:/program/daily_code/GNN/PeMSD7/src/model.py#L32-L52)

```python
class GCN(nn.Module):
    """图卷积神经网络"""
```

**功能**: 构建多层图卷积神经网络

**参数**:
- `num_nodes`: 图中节点数量
- `input_dim`: 输入特征维度
- `hidden_dims`: 隐藏层维度列表
- `output_dim`: 输出维度
- `dropout`: Dropout比例

**结构**:
- 多层 GraphConvolution 层堆叠
- 中间层使用 ReLU 激活函数和 Dropout
- 最后一层无激活函数

---

### 4.3 split_and_prepare_data 函数
**文件位置**: [data_utils.py](file:///d:/program/daily_code/GNN/PeMSD7/src/data_utils.py#L57-L100)

```python
def split_and_prepare_data(data, adj_matrix, train_ratio=0.8, seq_length=20, pred_length=1):
    """先划分训练集和测试集，再分别构建时间序列"""
```

**功能**: 在数据进入模型之前，先划分训练/测试集，再分别构建时间序列

**参数**:
- `data`: 原始交通数据 DataFrame [time_steps, num_nodes]
- `adj_matrix`: 邻接矩阵
- `train_ratio`: 训练集比例（默认 0.8）
- `seq_length`: 历史序列长度（默认 20）
- `pred_length`: 预测长度（默认 1）

**返回**:
- `train_seqs`: 训练序列 [train_samples, seq_length, num_nodes]
- `train_targets`: 训练目标 [train_samples, pred_length, num_nodes]
- `test_seqs`: 测试序列 [test_samples, seq_length, num_nodes]
- `test_targets`: 测试目标 [test_samples, pred_length, num_nodes]
- `adj_normalized`: 归一化邻接矩阵

**特点**: 确保训练和测试数据完全分离，避免数据泄露

---

### 4.4 create_sequences 函数
**文件位置**: [data_utils.py](file:///d:/program/daily_code/GNN/PeMSD7/src/data_utils.py#L39-L54)

```python
def create_sequences(data, seq_length=10, pred_length=1):
    """创建时间序列样本"""
```

**功能**: 将时间序列数据转换为监督学习样本

**参数**:
- `data`: 输入数据 [data_len, num_nodes]
- `seq_length`: 历史序列长度
- `pred_length`: 预测长度

**返回**:
- `sequences`: 输入序列 [num_samples, seq_length, num_nodes]
- `targets`: 目标值 [num_samples, pred_length, num_nodes]

---

### 4.5 train_traffic_gcn_custom 函数
**文件位置**: [train_eval.py](file:///d:/program/daily_code/GNN/PeMSD7/src/train_eval.py#L10-L86)

```python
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
```

**功能**: 训练 GCN 模型（接收已经构建好的训练数据）

**参数**:
- `train_seqs`: 训练序列 [train_samples, seq_length, num_nodes]
- `train_targets`: 训练目标 [train_samples, pred_length, num_nodes]
- `adj_normalized`: 归一化邻接矩阵
- `num_nodes`: 节点数量
- `epochs`: 训练轮数
- `learning_rate`: 学习率
- `batch_size`: 批次大小
- `hidden_dims`: 隐藏层维度列表
- `dropout`: dropout比例

**返回**:
- `model`: 训练好的模型
- `losses`: 训练损失列表

**特点**: 仅使用训练数据，无数据泄露

---

### 4.6 evaluate_on_test 函数
**文件位置**: [train_eval.py](file:///d:/program/daily_code/GNN/PeMSD7/src/train_eval.py#L89-L135)

```python
def evaluate_on_test(model, test_seqs, test_targets, adj_normalized, batch_size=32):
```

**功能**: 在测试集上评估模型（接收已经构建好的测试数据）

**参数**:
- `model`: 训练好的模型
- `test_seqs`: 测试序列 [test_samples, seq_length, num_nodes]
- `test_targets`: 测试目标 [test_samples, pred_length, num_nodes]
- `adj_normalized`: 归一化邻接矩阵
- `batch_size`: 批次大小

**返回**:
- `predictions`: [test_samples, num_nodes] 预测值
- `targets`: [test_samples, num_nodes] 真实值

---

### 4.7 compute_metrics 函数
**文件位置**: [train_eval.py](file:///d:/program/daily_code/GNN/PeMSD7/src/train_eval.py#L138-L161)

```python
def compute_metrics(predictions, targets):
    """计算评估指标"""
```

**计算的指标**:
- **MAE (Mean Absolute Error)**: 平均绝对误差
- **RMSE (Root Mean Squared Error)**: 均方根误差
- **MAPE (Mean Absolute Percentage Error)**: 平均绝对百分比误差
- **R² (R-squared)**: 决定系数

---

### 4.8 可视化函数
**plot_test_results**: [visualization.py](file:///d:/program/daily_code/GNN/PeMSD7/src/visualization.py#L6-L39)
- 绘制测试集预测结果与真实值对比图

**plot_training_loss**: [visualization.py](file:///d:/program/daily_code/GNN/PeMSD7/src/visualization.py#L42-L58)
- 绘制训练损失曲线

---

## 5. 数据处理流程

```
原始数据 (CSV)
    ↓
load_data() - 加载数据
    ↓
split_and_prepare_data() - 关键改进：先划分后构建
    ↓
┌─────────────────┬─────────────────┐
│   训练集划分    │   测试集划分    │
└─────────────────┴─────────────────┘
    ↓                   ↓
create_sequences()  create_sequences()
    ↓                   ↓
训练序列              测试序列
    ↓                   ↓
模型训练              模型评估
```
---

## 6. 训练与评估流程

### 6.1 训练流程
1. 调用 `split_and_prepare_data` 划分数据
2. 传入训练序列给 `train_traffic_gcn_custom`
3. 初始化 GCN 模型
   - 隐藏层: [128, 64, 32]
   - Dropout: 0.1
4. 训练循环 (100 epochs)
   - 前向传播
   - 计算 MSE 损失
   - 反向传播
   - 参数更新

### 6.2 评估流程
1. 传入测试序列给 `evaluate_on_test`
2. 模型设置为 eval 模式
3. 批量推理
4. 计算评估指标
5. 可视化结果

### 6.3 模型配置
| 参数 | 值 |
|------|-----|
| 序列长度 | 20 |
| 隐藏层维度 | [128, 64, 32] |
| Dropout | 0.1 |
| 学习率 | 0.005 |
| Batch 大小 | 32 |
| Epochs | 100 |
| 优化器 | Adam |
| 损失函数 | MSE |

---