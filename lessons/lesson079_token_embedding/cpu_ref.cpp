#include <cmath>

// CPU参考实现: Token嵌入层
void token_embedding_cpu(
    const int* token_ids, const int* position_ids,
    const float* token_embeddings, const float* position_embeddings,
    const float* gamma, const float* beta, float* output,
    int B, int T, int V, int P, int D, float eps) {

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int token_id = token_ids[b * T + t];
            int pos_id = position_ids[t];

            // 步骤1: Gather并相加
            float s[1024];  // 假设D <= 1024
            for (int d = 0; d < D; d++) {
                s[d] = token_embeddings[token_id * D + d] + position_embeddings[pos_id * D + d];
            }

            // 步骤2: 计算均值
            float mean = 0.0f;
            for (int d = 0; d < D; d++) mean += s[d];
            mean /= D;

            // 步骤3: 计算方差
            float var = 0.0f;
            for (int d = 0; d < D; d++) {
                float diff = s[d] - mean;
                var += diff * diff;
            }
            var /= D;

            // 步骤4: 归一化 + 缩放偏移
            float inv_std = 1.0f / sqrtf(var + eps);
            for (int d = 0; d < D; d++) {
                output[(b * T + t) * D + d] = gamma[d] * (s[d] - mean) * inv_std + beta[d];
            }
        }
    }
}
