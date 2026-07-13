// Expand: 在指定维度上复制扩展
// 简化版: src[K] -> dst[K * repeat], 每个元素重复 repeat 次
void expand_cpu(const float* src, float* dst, int k, int repeat) {
    for (int i = 0; i < k; i++)
        for (int r = 0; r < repeat; r++)
            dst[i * repeat + r] = src[i];
}
