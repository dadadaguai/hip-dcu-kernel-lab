# INT8 KV Cache Attention (INT8 KV缓存注意力)

## 题目描述
实现解码阶段的多头注意力，其中key和value缓存以int8存储并带有每token的缩放因子。这种内存布局相比float32将KV-cache带宽减半，用于TensorRT-LLM和vLLM等生产级LLM服务系统。

给定单个新token的查询张量 Q、int8 key缓存 K_int8、int8 value缓存 V_int8，以及每token缩放因子 k_scale 和 v_scale，反量化缓存并计算缩放点积注意力。

反量化：`K_float[h,s,d] = K_int8[h,s,d] × k_scale[h,s]`（V类似）

注意力：scale = 1/sqrt(head_dim), scores = Q @ K^T * scale, weights = softmax(scores), output = weights @ V

## 实现要求
- 实现 `solve(Q, K_int8, V_int8, k_scale, v_scale, output, num_heads, seq_len, head_dim)`
- 不改变函数签名，不使用外部库
- 使用每token缩放因子反量化
- 使用缩放点积注意力

## 约束条件
- 1 ≤ `num_heads` ≤ 64, 1 ≤ `seq_len` ≤ 32768
- 8 ≤ `head_dim` ≤ 256（8的倍数）
- K_int8, V_int8 值范围 [-128, 127]
- 性能测试使用 `num_heads`=32, `seq_len`=8192, `head_dim`=128
