# 2D Convolution (二维卷积)

## 题目描述
实现一个GPU程序，对输入矩阵执行2D卷积操作。给定输入矩阵和卷积核（filter），计算卷积输出。

卷积使用 "valid" 边界条件，即卷积核仅在与输入完全重叠的位置应用。

输入：
- `input`: 2D浮点矩阵，以行优先1D数组表示
- `kernel`: 2D卷积核，以行优先1D数组表示

输出矩阵尺寸：
- `output_rows = input_rows - kernel_rows + 1`
- `output_cols = input_cols - kernel_cols + 1`

卷积定义：
```
output[i][j] = Σ_m Σ_n input[i+m][j+n] * kernel[m][n]
```

## 实现要求
- 仅使用原生特性（不允许使用外部库）
- `solve` 函数签名必须保持不变
- 最终结果必须存储在 `output` 数组中

## 示例
```
输入 (3×3):        卷积核 (2×2):
1 2 3              0 1
4 5 6              1 0
7 8 9

输出 (2×2):
6  8
12 14
```

## 约束条件
- 1 ≤ `input_rows`, `input_cols` ≤ 3072
- 1 ≤ `kernel_rows`, `kernel_cols` ≤ 31
- `kernel_rows` ≤ `input_rows`
- `kernel_cols` ≤ `input_cols`
- 性能测试使用 `input` = 3072×3072, `kernel` = 15×15
