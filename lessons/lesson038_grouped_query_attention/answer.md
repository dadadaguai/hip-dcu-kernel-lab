# Grouped Query Attention (分组查询注意力)

## 题目描述
实现分组查询注意力（GQA），这是现代大语言模型（如LLaMA-3、Mistral、Gemma）使用的注意力机制。GQA通过在查询头组之间共享key和value头来减少推理时的KV-cache内存占用。

给定查询张量 Q（num_q_heads 个头）和 key/value 张量 K、V（各 num_kv_heads 个头），计算缩放点积注意力，其中每 num_q_heads/num_kv_heads 个连续查询头共享同一个key和value头。

计算步骤：
```
scale = 1 / sqrt(head_dim)
scores = Q @ K^T * scale
weights = softmax(scores)
output = weights @ V
```

## 实现要求
- 实现 `solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim)`
- 不改变函数签名，不使用外部库
- 将结果写入 `output` 缓冲区
- `num_q_heads` 始终能被 `num_kv_heads` 整除

## 约束条件
- 1 ≤ `num_kv_heads` ≤ `num_q_heads` ≤ 64
- 1 ≤ `seq_len` ≤ 4,096
- 8 ≤ `head_dim` ≤ 256（8的倍数）
- 所有张量为 float32
- 性能测试使用 `num_q_heads`=32, `num_kv_heads`=8, `seq_len`=1024, `head_dim`=128
