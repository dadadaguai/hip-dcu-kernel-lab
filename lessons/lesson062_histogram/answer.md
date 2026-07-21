# Histogram (直方图)

## 题目描述
编写GPU程序计算32位整数数组的直方图。直方图应统计范围[0, num_bins)内每个整数值的出现次数。给定长度为N的输入数组input和bin数量num_bins。

结果应为长度为num_bins的整数数组，每个元素表示对应索引值在输入数组中的出现次数。

## 实现要求
- 实现 `solve(input, histogram, N, num_bins)` 函数
- 不改变函数签名，不使用外部库
- 结果写入histogram数组
- 需要使用原子操作(atomicAdd)处理并发写入

## 示例
```
输入: input = [0, 1, 2, 1, 0], N = 5, num_bins = 3
输出: [2, 2, 1]

输入: input = [3, 3, 3, 3], N = 4, num_bins = 5
输出: [0, 0, 0, 4, 0]
```

## 约束条件
- 1 ≤ N ≤ 100,000,000
- 0 ≤ input[i] < num_bins
- 1 ≤ num_bins ≤ 1024
- 性能测试使用 N=50,000,000, num_bins=256
