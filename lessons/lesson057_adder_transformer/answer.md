# Adder Transformer (加法器Transformer)

## 题目描述
实现一个10参数的微型Transformer，用于两个10位数字的加法。这是一个自回归模型，使用RoPE位置编码、RMSNorm和SwiGLU门控。

模型架构（单层pre-norm transformer）：
- 隐藏维度2，1个注意力头，head_dim=2，词表大小10（数字0-9）
- 输入/输出嵌入共享

前向传播步骤：
1. Token Embedding: e(d) = [w0 - w1*d², -d]
2. Unit RMSNorm
3. Self-Attention (带RoPE, ω=2π/19)
4. MLP (SwiGLU + carry)
5. Final RMSNorm
6. Output Logits (与嵌入共享权重)

自回归解码：从31-token提示开始，重复11次生成11个输出token。

## 实现要求
- 实现 `solve(prompts, output, weights, batch_size)` 函数
- 不改变函数签名，不使用外部库
- 输出logits写入output缓冲区 [batch_size, 11, 10]

## 约束条件
- 1 ≤ batch_size ≤ 100,000
- prompts: int32张量，值在[0,9]
- weights: float32张量，恰好10个元素
- 性能测试使用 batch_size = 100,000
