#include <cmath>

// CPU参考实现: 衰减因果注意力 (RetNet Retention)
// output[n] = Σ(m=0..n) γ^(n-m) * (Q[n]·K[m])/√d * V[m]
void decaying_attention_cpu(const float* Q, const float* K, const float* V,
                            float* output, float gamma, int seq_len, int d_model) {
    float scale = 1.0f / sqrtf((float)d_model);

    for (int n = 0; n < seq_len; n++) {
        for (int d = 0; d < d_model; d++) {
            float sum = 0.0f;
            for (int m = 0; m <= n; m++) {
                float dot = 0.0f;
                for (int k = 0; k < d_model; k++)
                    dot += Q[n * d_model + k] * K[m * d_model + k];
                float weight = powf(gamma, (float)(n - m)) * dot * scale;
                sum += weight * V[m * d_model + d];
            }
            output[n * d_model + d] = sum;
        }
    }
}
