# Group Normalization (组归一化)

## 题目描述
实现4D激活张量的组归一化（Group Normalization），这是Stable Diffusion U-Net和许多ResNet变体中使用的归一化层。给定输入张量X，形状为(N, C, H, W)，将通道分成G个连续的组，每组C/G个通道。对每个(batch, group)对，在所有(C/G)×H×W个元素上计算均值和方差，归一化后再用逐通道参数gamma和beta进行缩放和偏移。

对每个batch索引n和组索引g：
- μ(n,g) = mean(X[n, c∈group_g, h, w])
- σ²(n,g) = var(X[n, c∈group_g, h, w])
- x̂ = (x - μ) / √(σ² + ε)
- y = γ_c × x̂ + β_c

其中 g(c) = ⌊c × G / C⌋ 将通道映射到其所属组。

## 实现要求
- 实现 `solve(X, Y, gamma, beta, N, C, H, W, G, eps)` 函数
- 不改变函数签名，不使用外部库
- 结果写入Y张量

## 示例
```
输入: N=1, C=4, H=2, W=2, G=2, eps=1e-5
      X[0,0]=[[1,1],[1,1]], X[0,1]=[[3,3],[3,3]]
      X[0,2]=[[2,2],[2,2]], X[0,3]=[[6,6],[6,6]]
      gamma=[1,1,1,1], beta=[0,0,0,0]
输出: Y[0,0]=[[-1,-1],[-1,-1]], Y[0,1]=[[1,1],[1,1]]
      Y[0,2]=[[-1,-1],[-1,-1]], Y[0,3]=[[1,1],[1,1]]
说明: Group 0 = channels {0,1}: mean=2, var=1, std=1
      Group 1 = channels {2,3}: mean=4, var=4, std=2
```

## 约束条件
- 1 ≤ N ≤ 32
- 1 ≤ C ≤ 1024，C能被G整除
- 1 ≤ G ≤ C
- 1 ≤ H, W ≤ 128
- eps = 1e-5
- -100.0 ≤ 输入值 ≤ 100.0
- 性能测试使用 N=8, C=512, H=64, W=64, G=32
