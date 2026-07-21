# Speculative Decoding Verification (推测解码验证)

## 题目描述
实现推测解码的token验证步骤。草稿模型提出T个token；目标模型在一次前向传播中评估它们并接受或拒绝每个token。给定B个序列，生成验证后的输出token。

对每个序列b，在每个草稿位置i = 0, ..., T-1：
- t_i = draft_tokens[b, i] — 草稿模型提出的token
- p_i(v) = draft_probs[b, i, v] — 草稿模型对token v的概率
- q_i(v) = target_probs[b, i, v] — 目标模型对token v的概率
- u_i = uniform_samples[b, i] — 位置i的预生成U[0,1)样本

验证过程：
1. 计算接受概率: α_i = min(1, q_i(t_i) / p_i(t_i))
2. 若 u_i < α_i: 接受t_i，继续位置i+1
3. 若 u_i ≥ α_i: 拒绝，停止。从调整分布重采样:
   adj(v) = max(0, q_i(v) - p_i(v)) / Σ max(0, q_i(v') - p_i(v'))
   使用逆CDF和r = uniform_samples[b, T]采样
4. 若所有T个token被接受: 从q_{T-1}使用uniform_samples[b, T]采样奖励token

## 实现要求
- 实现 `solve(draft_tokens, draft_probs, target_probs, uniform_samples, output_tokens, B, T, V)` 函数
- 不改变函数签名，不使用外部库
- 结果写入output_tokens缓冲区（形状[B, T+1]，int32）
- 内存布局为行主序

## 示例
```
输入: B=1, T=3, V=4
draft_tokens = [1, 2, 0]
p_0 = [0.10, 0.60, 0.20, 0.10], q_0 = [0.10, 0.50, 0.20, 0.20]
p_1 = [0.10, 0.20, 0.50, 0.20], q_1 = [0.30, 0.20, 0.20, 0.30]
uniform_samples = [0.50, 0.70, 0.30, 0.90]

位置0 (draft token=1): α_0 = min(1, 0.50/0.60) ≈ 0.833, u_0=0.50 < 0.833 → 接受token 1
位置1 (draft token=2): α_1 = min(1, 0.20/0.50) = 0.40, u_1=0.70 ≥ 0.40 → 拒绝
  adj = [0.20, 0, 0, 0.10], 归一化 = [2/3, 0, 0, 1/3]
  CDF = [0.667, 0.667, 0.667, 1.0], r=0.90 → token 3

输出: output_tokens = [1, 3, 0, 0]
```

## 约束条件
- 1 ≤ B ≤ 256
- 1 ≤ T ≤ 16
- 2 ≤ V ≤ 131,072
- 概率张量使用float32；token张量使用int32
- 性能测试使用 B=64, T=8, V=32768
