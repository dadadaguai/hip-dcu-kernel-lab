# 3D Convolution (3D卷积)

## 题目描述
实现3D卷积操作。给定3D输入体积和3D卷积核，计算卷积输出。使用"valid"边界条件（无填充）。

对于3D卷积，输出位置(i,j,k)处的值为：
output(i,j,k) = Σ_d Σ_r Σ_c input(i+d, j+r, k+c) × kernel(d, r, c)

输出维度：
- output_depth = input_depth - kernel_depth + 1
- output_rows = input_rows - kernel_rows + 1
- output_cols = input_cols - kernel_cols + 1

## 实现要求
- 实现 `solve(input, kernel, output, input_depth, input_rows, input_cols, kernel_depth, kernel_rows, kernel_cols)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存储在output中

## 示例
```
输入体积 3×3×3, 卷积核 2×2×2 (全1)
输出 2×2×2: 每个元素为对应2×2×2区域的和
```

## 约束条件
- 1 ≤ input_depth, input_rows, input_cols ≤ 256
- 1 ≤ kernel_depth, kernel_rows, kernel_cols ≤ 5
- kernel各维度 ≤ input对应维度
- 性能测试使用 input_cols=128, input_rows=128, kernel_cols=5, kernel_rows=5
