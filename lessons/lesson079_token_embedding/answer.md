# Token Embedding Layer (Token嵌入层)

## 题目描述
实现Transformer模型（如BERT）起始处使用的输入嵌入层。对批次中的每个token，使用token_ids从token_embeddings表中获取一行，使用position_ids从position_embeddings表中获取一行，将两个向量相加，然后沿嵌入维度应用带可学习缩放和偏移参数的层归一化。

形式化定义，对批次索引b和时间步t：
- s_{b,t} = E_T[token_ids_{b,t}] + E_P[position_ids_t] ∈ R^D

其中E_T ∈ R^{V×D}和E_P ∈ R^{P×D}分别是token和位置嵌入表。输出为：
- μ_{b,t} = (1/D) × Σ_d s_{b,t,d}
- σ²_{b,t} = (1/D) × Σ_d (s_{b,t,d} - μ_{b,t})²
- y_{b,t,d} = γ_d × (s_{b,t,d} - μ_{b,t}) / √(σ²_{b,t} + ε) + β_d

## 实现要求
- 实现 `solve(token_ids, position_ids, token_embeddings, position_embeddings, gamma, beta, output, B, T, V, P, D, eps)` 函数
- 不改变函数签名，不使用外部库
- token_ids形状(B, T)，position_ids形状(T)，均为int32
- token_embeddings形状(V, D)，position_embeddings形状(P, D)
- gamma和beta形状均为(D)
- 方差计算不使用贝塞尔校正（除以D而非D-1）
- 结果写入形状(B, T, D)的output张量

## 示例
```
输入: B=1, T=2, V=3, P=2, D=4, eps=1e-5
      token_ids = [[2, 0]]
      position_ids = [0, 1]
      token_embeddings = [[1,2,3,4], [0,1,0,-1], [2,0,-2,0]]
      position_embeddings = [[0,0,0,0], [1,0,-1,0]]
      gamma = [1,1,1,1], beta = [0,0,0,0]
输出: output = [[[1.4142, 0, -1.4142, 0], [-0.5773, -0.5773, -0.5773, 1.7320]]]
```

## 约束条件
- 1 ≤ B ≤ 64
- 1 ≤ T ≤ 1,024
- 1 ≤ V ≤ 50,000
- 1 ≤ P ≤ 4,096
- 1 ≤ D ≤ 1,024
- 0 ≤ token_ids值 < V
- 0 ≤ position_ids值 < P
- eps = 1e-5
- 性能测试使用 B=32, T=512, V=30000, P=2048, D=768
