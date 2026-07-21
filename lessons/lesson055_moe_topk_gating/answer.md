# MoE Top-K Gating (混合专家Top-K门控)

## 题目描述
实现混合专家(MoE)模型的Top-K门控。给定logit矩阵 [M, E]（M个token，E个专家），找出每行中k个最大值，提取其索引，并应用softmax得到混合权重。

对于每行i：
1. indices_i, vals_i = TopK(logits_i, k)
2. weights_i = Softmax(vals_i)

选中的专家必须按logit值降序排列。

## 实现要求
- 实现 `solve(logits, topk_weights, topk_indices, M, E, k)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存储在topk_weights和topk_indices中

## 示例
```
输入: logits = [[1,2,3,4],[4,3,2,1]], M=2, E=4, k=2
输出: topk_weights = [[0.7311, 0.2689], [0.7311, 0.2689]]
      topk_indices = [[3, 2], [0, 1]]
```

## 约束条件
- 1 ≤ M ≤ 10,000 (token数)
- 1 ≤ E ≤ 256 (专家数)
- 1 ≤ k ≤ E
- 性能测试使用 M=1024, k=2
