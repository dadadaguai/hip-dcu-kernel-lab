# Categorical Cross-Entropy Loss (分类交叉熵损失)

## 题目描述
实现GPU上的分类交叉熵损失计算。给定预测logits矩阵Z (N×C)和真实标签向量true_labels (N)，计算批次平均交叉熵损失。

单样本损失公式（数值稳定版本）：
Loss_j = log(Σ_k e^(z_jk)) - z_j[y_j]

最终输出为N个样本的平均损失：L = (1/N) × Σ Loss_j

## 实现要求
- 实现 `solve(logits, true_labels, loss, N, C)` 函数
- 不改变函数签名，不使用外部库
- 最终结果（平均损失）存储在loss中

## 示例
```
输入: N=2, C=3
logits = [[1.0, 2.0, 0.5], [0.1, 3.0, 1.5]]
true_labels = [1, 1]
输出: loss = 0.3548926
```

## 约束条件
- 1 ≤ N ≤ 10,000
- 2 ≤ C ≤ 1,000
- -10.0 ≤ logits[i,j] ≤ 10.0
- 0 ≤ true_labels[i] < C
- 性能测试使用 N = 10,000
