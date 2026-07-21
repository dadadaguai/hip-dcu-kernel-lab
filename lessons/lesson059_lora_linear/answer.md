# LoRA Linear (LoRA线性层)

## 题目描述
实现LoRA（低秩自适应）线性层前向传播。给定输入矩阵x (batch×d_in)、基础权重W (d_out×d_in)、LoRA下投影A (rank×d_in)和上投影B (d_out×rank)，计算：

output = x × W^T + lora_scale × (x × A^T) × B^T

## 实现要求
- 实现 `solve(x, W, A, B, output, lora_scale, batch, d_in, d_out, rank)` 函数
- 不改变函数签名，不使用外部库
- 结果写入output

## 示例
```
x = [[1,0,-1,2],[0,1,1,-1]], W = I(3×4), A = [[1,0,0,0],[0,1,0,0]], B = [[1,0],[0,1],[0,0]]
lora_scale = 0.5
输出: [[1.5, 0, -1], [0, 1.5, 1]]
```

## 约束条件
- 1 ≤ batch ≤ 1,024
- 1 ≤ d_in, d_out ≤ 8,192
- 1 ≤ rank ≤ 256, rank < min(d_in, d_out)
- 所有张量为float32
- 性能测试使用 batch=256, d_in=4096, d_out=4096, rank=64
