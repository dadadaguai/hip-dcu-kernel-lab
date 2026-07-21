# Top-P Sampling (Top-P采样/核采样)

## 题目描述
实现LLM推理中的top-p（核）采样。

Top-p采样是一种文本生成技术，从累积概率超过阈值p的最小token集合中采样。步骤：
1. 使用softmax将logits转换为概率
2. 按概率降序排序token
3. 找到累积概率≥p的最小集合（"核"）
4. 将核内概率重新归一化使其和为1
5. 使用提供的随机种子从核中采样token

## 实现要求
- 实现 `solve(logits, sampled_token, p, seed, vocab_size)` 函数
- 不改变函数签名，不使用外部库
- 确保softmax的数值稳定性

## 示例
```
输入: logits = [1.0, 2.0, 3.0, 0.5], p = 0.9, seed = 42
输出: sampled_token = 2 或 1 (概率最高的token)

输入: logits = [10.0, 1.0, 1.0], p = 0.5, seed = 123
输出: sampled_token = 0 (单个token主导概率质量)
```

## 约束条件
- 3 ≤ vocab_size ≤ 50,000
- -100.0 ≤ logits[i] ≤ 100.0
- 0.0 < p ≤ 1.0
- 0 ≤ sampled_token < vocab_size
- 性能测试使用 vocab_size = 50,000
