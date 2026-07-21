# INT4 MatMul (INT4量化矩阵乘法)

## 题目描述
实现仅权重的INT4量化矩阵乘法(W4A16)，这是现代LLM推理的核心kernel。给定float16激活矩阵x (M×K)和打包INT4格式的权重矩阵，计算输出 y = x × W^T (M×N)。

打包格式：每字节存储两个INT4权重。高4位存w[n,2i]，低4位存w[n,2i+1]。INT4值无符号范围[0,15]，偏移8后有符号值[-8,7]。

反量化：W[n,k] = (nibble[n,k] - 8) × scales[n, k//group_size]

## 实现要求
- 实现 `solve(x, w_q, scales, y, M, N, K, group_size)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存储在y中

## 示例
```
M=2, N=4, K=4, group_size=2
x = [[1,0,1,0],[0,1,0,1]] (float16)
输出: y = [[1,2,-1,0],[1,2,-1,0]] (float16)
```

## 约束条件
- 1 ≤ M, N, K ≤ 8,192
- K可被2和group_size整除
- group_size ∈ {2,4,8,16,32,64,128}
- x和scales为float16，w_q为uint8，y为float16
- 性能测试使用 M=4096, N=4096, K=4096, group_size=128
