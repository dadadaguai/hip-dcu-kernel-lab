# 2D Max Pooling (2D最大池化)

## 题目描述
实现2D最大池化操作用于图像/特征图下采样。给定输入张量，通过指定核大小、步长和填充进行最大池化。

对于每个输出位置(n, c, h_out, w_out)：
output[n,c,h_out,w_out] = max(input[n,c, h:h+kernel, w:w+kernel])
其中 h = h_out * stride - padding, w = w_out * stride - padding

## 实现要求
- 实现 `solve(input, output, N, C, H, W, kernel_size, stride, padding)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存储在output张量中

## 示例
```
输入: 1×1×3×3, kernel=2, stride=1, padding=0
[[[[1,2,3],[4,5,6],[7,8,9]]]]
输出: [[[[5,6],[8,9]]]]
```

## 约束条件
- 1 ≤ N ≤ 100 (batch)
- 1 ≤ C ≤ 512 (channels)
- 1 ≤ H, W ≤ 1024
- 1 ≤ kernel_size ≤ 16
- 1 ≤ stride ≤ 16
- 0 ≤ padding ≤ 16
- 性能测试使用 N=4, kernel_size=3, stride=2
