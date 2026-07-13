// Broadcast: 将长度为 1 的维度复制扩展到目标大小
// 简化版: src 长度为 K, _dst 长度为 K * repeat
void broadcast_cpu(const float* src, float* dst, int k, int repeat) {
    for (int r = 0; r < repeat; r++)
        for (int i = 0; i < k; i++)
            dst[r * k + i] = src[i];
}
