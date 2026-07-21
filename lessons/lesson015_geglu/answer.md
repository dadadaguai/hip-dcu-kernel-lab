# GEGLU (Gaussian Error Gated Linear Unit)

## 题目描述
实现 Gaussian Error Gated Linear Unit (GEGLU) 激活函数的前向传播。

GEGLU 定义为：
```
GEGLU(x, gate) = GELU(gate) * x
其中 GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
```

## 实现要求
- 不允许使用外部库
- `solve` 函数签名必须保持不变
- 最终结果必须存储在 `output` 中

## 示例
```
输入: x = [1.0, 2.0], gate = [0.5, -0.5]
计算:
  GELU(0.5) ≈ 0.5 * 0.5 * (1 + tanh(0.7979 * (0.5 + 0.044715 * 0.125))) ≈ 0.3457
  GELU(-0.5) ≈ 0.5 * (-0.5) * (1 + tanh(0.7979 * (-0.5 - 0.0056))) ≈ -0.1543
输出: [0.3457, -0.3086]
```

## 约束条件
- 1 ≤ `N` ≤ 10,000,000
- 性能测试使用 `N` = 1,000,000
