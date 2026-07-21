# SwiGLU (Swish-Gated Linear Unit)

## 题目描述
实现 Swish-Gated Linear Unit (SwiGLU) 激活函数的前向传播。

SwiGLU 定义为：
```
SwiGLU(x, gate) = SiLU(gate) * x
其中 SiLU(x) = x * sigmoid(x) = x / (1 + e^(-x))
```

## 实现要求
- 不允许使用外部库
- `solve` 函数签名必须保持不变
- 最终结果必须存储在 `output` 中

## 示例
```
输入: x = [1.0, 2.0], gate = [0.5, -0.5]
计算:
  SiLU(0.5) = 0.5 * sigmoid(0.5) = 0.5 * 0.6225 = 0.3112
  SiLU(-0.5) = -0.5 * sigmoid(-0.5) = -0.5 * 0.3775 = -0.1888
输出: [0.3112, -0.3776]
```

## 约束条件
- 1 ≤ `N` ≤ 10,000,000
- 性能测试使用 `N` = 1,000,000
