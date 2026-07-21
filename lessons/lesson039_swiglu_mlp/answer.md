# SwiGLU MLP Block (SwiGLU前馈网络)

## 题目描述
实现SwiGLU MLP块——现代大语言模型（LLaMA、Mistral、Gemma等）使用的前馈网络。

给定输入矩阵 x [M, d_model] 和三个权重矩阵 W_gate、W_up（各 [d_model, d_ffn]）和 W_down [d_ffn, d_model]，计算：
```
output = (SiLU(x × W_gate) ⊙ (x × W_up)) × W_down
```
其中 SiLU(z) = z × sigmoid(z)，⊙ 表示逐元素乘法。

## 实现要求
- 实现 `solve` 函数，签名不变
- 不使用外部库
- 将结果写入 `output`

## 示例
```
M=2, d_model=2, d_ffn=4
x = [[1,0],[0,1]]
W_gate = W_up = [[1,0,0,0],[0,1,0,0]]
W_down = [[1,0],[0,1],[0,0],[0,0]]

output ≈ [[0.7311, 0], [0, 0.7311]]
```

## 约束条件
- 1 ≤ `M` ≤ 65,536
- 1 ≤ `d_model` ≤ 8,192
- 1 ≤ `d_ffn` ≤ 32,768
- 所有张量为 float32
- 性能测试使用 `M`=512, `d_model`=4096, `d_ffn`=14336
