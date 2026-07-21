#include <vector>
#include <cmath>
#include <algorithm>

// CPU版本: ALiBi Attention
void alibi_attention_cpu(const float* Q, const float* K, const float* V,
                         float* output, float alpha, int M, int N, int d) {
    float scale = 1.0f / sqrtf((float)d);
    for (int i = 0; i < M; i++) {
        std::vector<float> scores(N);
        float max_s = -1e30f;
        for (int j = 0; j < N; j++) {
            float dot = 0.0f;
            for (int k = 0; k < d; k++)
                dot += Q[i * d + k] * K[j * d + k];
            scores[j] = dot * scale + alpha * (float)(i - j);
            max_s = std::max(max_s, scores[j]);
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < N; j++) { scores[j] = expf(scores[j] - max_s); sum_exp += scores[j]; }
        for (int j = 0; j < N; j++) scores[j] /= sum_exp;

        for (int k = 0; k < d; k++) {
            float val = 0.0f;
            for (int j = 0; j < N; j++)
                val += scores[j] * V[j * d + k];
            output[i * d + k] = val;
        }
    }
}
