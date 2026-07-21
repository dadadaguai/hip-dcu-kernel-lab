# Decaying Causal Attention (衰减因果注意力)

## 题目描述
实现衰减因果注意力（RetNet的Retention机制）。给定Q、K、V矩阵(seq_len×d_model)和衰减因子γ∈(0,1]，计算非归一化因果注意力输出：

output[n] = Σ(m=0..n) γ^(n-m) × (Q[n]·K[m])/√d_model × V[m]

与标准softmax注意力不同，这里没有归一化——权重从当前位置向后几何衰减。

## 实现要求
- 实现 `solve(Q, K, V, output, gamma, seq_len, d_model)` 函数
- 不改变函数签名，不使用外部库
- 结果写入output

## 示例
```
seq_len=2, d_model=4, gamma=0.5
Q=K=[[1,1,0,0],[1,1,0,0]], V=[[4,8,12,16],[4,8,12,16]]
输出: [[2,4,6,8],[3,6,9,12]]
```

## 约束条件
- 1 ≤ seq_len ≤ 8,192
- 1 ≤ d_model ≤ 256
- 0 < γ ≤ 1
- 性能测试使用 seq_len=4096, d_model=64
