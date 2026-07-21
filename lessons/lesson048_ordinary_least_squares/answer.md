# Ordinary Least Squares (普通最小二乘回归)

## 题目描述
在GPU上求解OLS回归问题。给定特征矩阵X (n_samples × n_features)和目标向量y (n_samples)，计算使残差平方和最小的系数向量β：

min_β ||Xβ - y||²

闭合解为：β = (X^T X)^(-1) X^T y

## 实现要求
- 实现 `solve(X, y, beta, n_samples, n_features)` 函数
- 不改变函数签名，不使用外部库
- 最终系数存储在beta向量中
- 假设X满秩（X^T X可逆）

## 示例
```
X (5×3), y (5×1)
输出: β = [13.97, 29.12, 61.05]
```

## 约束条件
- 1 ≤ n_samples ≤ 100,000
- 1 ≤ n_features ≤ 1,000
- n_samples ≥ n_features
- -1000.0 ≤ X, y中的值 ≤ 1000.0
- 性能测试使用 n_features=32, n_samples=32
