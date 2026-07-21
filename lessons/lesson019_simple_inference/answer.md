# Simple Inference (简单推理)

## 题目描述
在GPU上运行一个简单的两层神经网络推理。

给定输入张量和训练好的权重，计算前向传播：
```
hidden = ReLU(input @ W1 + b1)
output = hidden @ W2 + b2
```

## 实现要求
- 不允许使用外部库
- `solve` 函数签名必须保持不变
- 最终结果必须存储在 `output` 中

## 网络结构
- 输入: [batch, hidden_dim]
- 第一层: Linear(hidden_dim, hidden_dim) + ReLU
- 第二层: Linear(hidden_dim, out_dim)
- 输出: [batch, out_dim]

## 约束条件
- 1 ≤ batch ≤ 1024
- 1 ≤ hidden_dim ≤ 512
- 1 ≤ out_dim ≤ 100
- 性能测试使用 batch=256, hidden_dim=256, out_dim=10
