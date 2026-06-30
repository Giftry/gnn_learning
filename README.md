# PeMSD7 交通流量预测 - 图神经网络模型库

基于 PeMSD7 数据集的交通流量预测项目，包含多种图神经网络模型的实现与对比。

## 项目结构

```
PeMSD7/
├── src/                    # 源代码
│   ├── model/              # 模型实现
│   │   ├── gcn.py          # 图卷积网络 (GCN)
│   │   ├── resgcn.py       # 残差图卷积网络
│   │   ├── gat.py          # 图注意力网络 (GAT)
│   │   ├── tgcn.py         # 时间图卷积网络 (T-GCN)
│   │   ├── stgcn.py        # 时空图卷积网络 (STGCN)
│   │   ├── astgcn.py       # 注意力时空图卷积网络 (ASTGCN)
│   │   ├── mlp.py          # 多层感知机
│   │   └── lstm.py         # LSTM 网络
│   ├── data_utils.py       # 数据加载与预处理
│   ├── pipeline.py         # 训练流程
│   ├── train_eval.py       # 训练与评估
│   └── visualization.py    # 可视化工具
├── notebooks/              # Jupyter Notebook
│   ├── baseline_comparison.ipynb  # 基线模型对比
│   ├── stgcn.ipynb         # STGCN 实现
│   ├── mhstgcn.ipynb       # 多头时空注意力 STGCN
├── config.yaml             # 配置文件
├── main.py                 # 主入口
└── README.md               # 说明文档
```

## 支持的模型

| 模型 | 描述 | 特点 |
|------|------|------|
| **GCN** | 图卷积网络 | 基础空间图卷积 |
| **ResGCN** | 残差图卷积网络 | 带残差连接的 GCN |
| **GAT** | 图注意力网络 | QKV-based 空间注意力 |
| **TGCN** | 时间图卷积网络 | GRU + GCN 结合 |
| **STGCN** | 时空图卷积网络 | 时间卷积 + 空间图卷积 |
| **ASTGCN** | 注意力时空图卷积网络 | 时间卷积 + 时空注意力机制 |
| **MLP** | 多层感知机 | 基线模型 |
| **LSTM** | LSTM 网络 | 时间序列基线 |

## 数据集

使用 PeMSD7 数据集（加州交通流量数据）：
- 节点数量：228 个交通传感器
- 数据来源：[PeMSD 数据集](https://pems.dot.ca.gov/)

数据应放置在 `PeMSD7_Full/` 目录下：
```
PeMSD7_Full/
├── PeMSD7_V_228.csv        # 流量数据
├── PeMSD7_W_228.csv        # 邻接矩阵（距离）
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch pandas numpy matplotlib scikit-learn pyyaml
```

### 2. 配置模型

修改 `config.yaml` 选择模型和参数：

```yaml
model:
  type: "astgcn"        # 模型类型: gcn, gat, tgcn, stgcn, astgcn, mlp
  hidden_dims: [64, 32] # 隐藏层维度
  dropout: 0.1
  Kt: 3                 # 时间卷积核大小 (STGCN/ASTGCN)
```

### 3. 运行训练

```bash
python main.py
```

或使用自定义配置：

```bash
python main.py --config my_config.yaml
```

## 配置说明

### 数据配置

```yaml
data:
  data_dir: "./PeMSD7_Full"
  num_nodes: 228          # 节点数量
  train_ratio: 0.7        # 训练集比例
  val_ratio: 0.1          # 验证集比例
  seq_length: 12          # 历史序列长度
  pred_length: 9          # 预测长度
```

### 模型配置

```yaml
model:
  type: "stgcn"           # 选择模型
  hidden_dims: [64, 32]
  dropout: 0.1
  Kt: 3                   # 时间卷积核大小
  n_heads: 4              # GAT 注意力头数
  alpha: 0.2              # GAT LeakyReLU 参数
```

### 训练配置

```yaml
training:
  epochs: 200
  learning_rate: 0.002
  batch_size: 64
  early_stopping_patience: 20
```

## 模型详情

### ASTGCN (注意力时空图卷积网络)

核心架构：
- **时间卷积**: 在时间维度上的 1D 卷积
- **空间注意力**: QKV-based 注意力，学习节点间关系
- **时间注意力**: 学习不同时间步的重要性
- **融合机制**: 可训练权重融合空间和时间注意力

```python
# ASTGCN 结构
TemporalConv → SpatialAttention → TemporalAttention → TemporalConv → Output
```

### STGCN (时空图卷积网络)

核心架构：
- **时间卷积**: 1D 卷积捕捉时间依赖
- **空间图卷积**: 一阶 GCN 聚合邻居信息
- **残差连接**: 保持信息流

```python
# STGCN Block 结构
TemporalConv → GraphConv → TemporalConv + Residual → LayerNorm
```

## 评估指标

- **MAE**: 平均绝对误差
- **RMSE**: 均方根误差
- **R²**: 决定系数

## 可视化

训练完成后自动生成：
- 测试集预测对比图
- 训练损失曲线

## 引用

如果使用本项目，请引用相关论文：

- STGCN: [Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting](https://arxiv.org/abs/1709.04875)
- GAT: [Graph Attention Networks](https://arxiv.org/abs/1710.10903)

## License

MIT License