# 3D Subarray Sum (3D子数组求和)

## 题目描述
计算3D整数数组的子数组之和。

给定输入3D数组 input (N×M×K)，以及深度索引 S_DEP/E_DEP、行索引 S_ROW/E_ROW、列索引 S_COL/E_COL（均为包含的0-based起止索引），计算 input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL] 的和。

## 实现要求
- 实现 `solve(input, output, N, M, K, S_DEP, E_DEP, S_ROW, E_ROW, S_COL, E_COL)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存储在output变量中

## 示例
```
输入: [[[1,2,3],[4,5,1]],[[1,1,1],[2,2,2]]], N=2,M=2,K=3
S_DEP=0, E_DEP=1, S_ROW=0, E_ROW=0, S_COL=1, E_COL=2
输出: 7 (即 2+3+1+1=7)

输入: [[[5,10],[5,2],[2,2]]], N=1,M=3,K=2
S_DEP=0, E_DEP=0, S_ROW=0, E_ROW=2, S_COL=1, E_COL=1
输出: 14 (即 10+2+2=14)
```

## 约束条件
- 1 ≤ N, M, K ≤ 500
- 1 ≤ input[i] ≤ 10
- 0 ≤ S_DEP ≤ E_DEP ≤ N-1
- 0 ≤ S_ROW ≤ E_ROW ≤ M-1
- 0 ≤ S_COL ≤ E_COL ≤ K-1
- 性能测试使用 N=500, M=500, K=500
