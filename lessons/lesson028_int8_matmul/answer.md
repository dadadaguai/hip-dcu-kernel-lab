# INT8 Quantized MatMul (INT8量化矩阵乘法)

## 题目描述
实现8位有符号整数矩阵的量化矩阵乘法。给定输入矩阵 A (M×K) 和 B (K×N)，量化缩放因子 scale_A、scale_B、scale_C，零点 zero_point_A、zero_point_B、zero_point_C，计算：

```
C_quant(i,j) = clamp(round(Σ_k (A[i,k] - zA)(B[k,j] - zB) * sA * sB / sC) + zC, -128, 127)
```

## 实现要求
- 不允许使用外部库
- `solve` 函数签名必须保持不变
- 最终结果必须以 `int8` 存储在输出矩阵 C 中
- 在int32中累加，在float32中缩放，四舍五入到最近整数，加上 zero_point_C，然后clamp到 [-128, 127]

## 示例
```
输入:
A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
M=2, N=2, K=2
scale_A=0.1, scale_B=0.2, scale_C=0.05
zero_point_A=0, zero_point_B=0, zero_point_C=0

输出:
C = [[19, 22], [43, 50]]
```

## 约束条件
- 1 ≤ `M`, `N`, `K` ≤ 4096
- `scale_A`, `scale_B`, `scale_C` 为正浮点数
- -128 ≤ `zero_point_A`, `zero_point_B`, `zero_point_C` ≤ 127
- 性能测试使用 `M` = 8192, `N` = 4096, `K` = 2048
